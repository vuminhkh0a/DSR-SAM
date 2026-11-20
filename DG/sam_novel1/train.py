"""SAM-novel1 training: segmentation loss only.

  * Loss: L_seg = CE + Dice on the sigmoid predictions.
  * Optimizer: AdamW over trainable parameters (LoRA + ResNet/CAM branch +
    mask decoder), base_lr = 5e-4, weight_decay = 0.1.
  * Linear warm-up of 250 iterations (same as DSR-SAM2), global grad-norm
    clip 1.0, early stopping disabled (patience=0).
  * No EMA, no KD, no CKA/auxiliary loss.
  * Checkpoints save every trainable parameter plus all buffers (so the
    ResNet BatchNorm running statistics are preserved); frozen SAM weights
    are reloaded from the SAM checkpoint.
"""
import os
import sys
import time

import torch
import torch.nn as nn
import torch.optim as optim

from utils.metrics import loss_ce, loss_dice, metric_dice_iou_prec_rec_hd95


class SegLoss(nn.Module):
    """L_seg = CE + Dice on sigmoid probabilities."""

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        ce = loss_ce(probs, targets)
        dice = loss_dice(probs, targets)
        return ce + dice, ce, dice


def format_duration(seconds):
    h, r = divmod(int(seconds), 3600)
    m, s = divmod(r, 60)
    return f'{h:02d}:{m:02d}:{s:02d}'


def checkpoint_state(model):
    """Trainable parameters + all buffers (keeps BN running stats)."""
    keep = {n for n, p in model.named_parameters() if p.requires_grad}
    keep |= {n for n, _ in model.named_buffers()}
    return {k: v.detach().cpu() for k, v in model.state_dict().items()
            if k in keep}


def save_checkpoint(model, path):
    torch.save(checkpoint_state(model), path)


def train_one_epoch(model, loader, device, optimizer, seg_loss, cfg, iter_num):
    model.train()
    running_loss = 0.0
    running_ce = 0.0
    running_dice = 0.0
    lr_ = cfg['base_lr']

    for images, masks, bbox in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        bbox = bbox.to(device, non_blocking=True)

        if iter_num < cfg['warmup_period']:
            lr_ = cfg['base_lr'] * ((iter_num + 1) / cfg['warmup_period'])
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr_
        iter_num += 1

        optimizer.zero_grad()
        outputs = model(images, multimask_output=False,
                        image_size=images.shape[-1], bbox_input=bbox)
        loss, loss_ce_, loss_dice_ = seg_loss(outputs['masks'], masks)

        if not torch.isfinite(loss):
            print(f'  [warn] non-finite loss ({loss.item()}); skipping batch')
            optimizer.zero_grad(set_to_none=True)
            continue

        loss.backward()

        grad_clip = cfg.get('grad_clip_norm', 1.0)
        if grad_clip and grad_clip > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for group in optimizer.param_groups for p in group['params']],
                grad_clip)
            if not torch.isfinite(grad_norm):
                print(f'  [warn] non-finite gradient (norm={grad_norm.item()}); '
                      f'skipping batch')
                optimizer.zero_grad(set_to_none=True)
                continue

        optimizer.step()

        running_loss += loss.item()
        running_ce += loss_ce_.item()
        running_dice += loss_dice_.item()

    n = max(len(loader), 1)
    return running_loss / n, running_ce / n, running_dice / n, lr_, iter_num


@torch.no_grad()
def validate_epoch(model, loader, device):
    model.eval()
    running_loss = 0.0
    running_dice = 0.0
    running_iou = 0.0
    running_precision = 0.0
    running_recall = 0.0
    running_hd95 = 0.0

    for images, masks, bbox in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        bbox = bbox.to(device, non_blocking=True)

        outputs = model(images, multimask_output=False,
                        image_size=images.shape[-1], bbox_input=bbox)
        probs = torch.sigmoid(outputs['masks'].float())
        running_loss += ((loss_ce(probs, masks) + loss_dice(probs, masks)) / 2).item()

        results = metric_dice_iou_prec_rec_hd95(y_pred=probs, y_true=masks,
                                                with_hd95=True, threshold=0.5)
        running_dice += results['dice']
        running_iou += results['iou']
        running_precision += results['precision']
        running_recall += results['recall']
        running_hd95 += results['hd95']

    n = max(len(loader), 1)
    return (running_loss / n, running_dice / n * 100, running_iou / n * 100,
            running_precision / n * 100, running_recall / n * 100,
            running_hd95 / n)


def train_sam_novel1(model, train_loader, val_loader, device, cfg):
    model_dir = cfg['model_dir']
    prefix = cfg['prefix']
    n_epochs = cfg['n_epochs']
    base_lr = cfg['base_lr']
    patience = cfg.get('patience', 0)  # 0 = disabled

    os.makedirs(model_dir, exist_ok=True)
    best_path = os.path.join(model_dir, f'{prefix}_best.pth')
    last_path = os.path.join(model_dir, f'{prefix}_last.pth')

    seg_loss = SegLoss()
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=base_lr, betas=(0.9, 0.999), weight_decay=0.1)

    iter_num = 0
    best_val_loss = float('inf')
    epochs_no_improve = 0
    start_time = time.time()
    epoch_times = []

    for epoch in range(1, n_epochs + 1):
        epoch_start = time.time()
        print(f'Epoch [{epoch}/{n_epochs}]')
        sys.stdout.flush()

        (train_loss, train_ce, train_dice, lr_now,
         iter_num) = train_one_epoch(
            model, train_loader, device, optimizer, seg_loss, cfg, iter_num)
        (val_epoch_loss, val_dice, val_iou, val_prec, val_rec,
         val_hd95) = validate_epoch(model, val_loader, device)

        is_best = val_epoch_loss < best_val_loss
        prev_str = f'{best_val_loss:.4f}' if best_val_loss != float('inf') else 'N/A'
        if is_best:
            best_val_loss = val_epoch_loss
            epochs_no_improve = 0
            save_checkpoint(model, best_path)
        else:
            epochs_no_improve += 1

        epoch_time = time.time() - epoch_start
        epoch_times.append(epoch_time)
        elapsed = time.time() - start_time
        avg_time = sum(epoch_times) / len(epoch_times)
        remaining = avg_time * (n_epochs - epoch)

        print(f'  Train Loss: {train_loss:.4f} | CE: {train_ce:.4f} | '
              f'Dice: {train_dice:.4f} | Val Loss: {val_epoch_loss:.4f} | '
              f'Best Val Loss: {best_val_loss:.4f}')
        print(f'  Dice: {val_dice:.2f}  IoU: {val_iou:.2f}  '
              f'Prec: {val_prec:.2f}  Rec: {val_rec:.2f}  HD95: {val_hd95:.2f}')
        print(f'  Lr: {lr_now:.6f}')
        print(f'  Time: {format_duration(epoch_time)} | '
              f'Avg: {format_duration(avg_time)} | '
              f'Elapsed: {format_duration(elapsed)} | '
              f'Remaining: {format_duration(remaining)}')
        if is_best:
            print(f'  >>> New Best Validation Loss | Previous: {prev_str} | '
                  f'Current : {val_epoch_loss:.4f}')
        if patience > 0:
            print(f'  Early stopping patience: {epochs_no_improve}/{patience}')
        sys.stdout.flush()

        if patience > 0 and epochs_no_improve >= patience:
            print(f'  >>> Early stopping triggered after {epochs_no_improve} '
                  f'epochs without improvement')
            break

    if cfg.get('save_last_epoch', False):
        save_checkpoint(model, last_path)
        print(f'Last epoch weights saved (filename: {os.path.basename(last_path)}) '
              f'-> {last_path}')
    print(f'\nSAM-novel1 training complete. Best Val Loss: {best_val_loss:.4f}')
    sys.stdout.flush()
    return best_val_loss
