"""SAM-novel3 training.

Loss:
    L_sup   = CE + Dice on sigmoid predictions
    L_total = L_sup + L_imp + L_load (MBPFMoE balance losses, train only;
              returned in outputs['aux'] while the model is in train mode)
"""
import os
import sys
import time

import torch
import torch.nn as nn
import torch.optim as optim

from utils.metrics import loss_ce, loss_dice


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


def save_checkpoint(model, path, protected_path=None):
    """Save trainable params + buffers, never the pretrained SAM weights."""
    if protected_path is not None:
        if os.path.realpath(path) == os.path.realpath(protected_path):
            raise ValueError(
                'Refusing to overwrite the pretrained SAM checkpoint: '
                f'{protected_path}')
    torch.save(checkpoint_state(model), path)


def _partner_batch(dataset, n_samples, device, per_band=False, num_bands=1):
    """Random training images (different draw per call) for band mixing.

    The partner is only used for the amplitude of its bands, never for the
    label.  A partner that happens to be the same image is a no-op mix.

    ``per_band=False`` draws one image per sample, reused for every band
    (``(B,3,H,W)``).  ``per_band=True`` draws one image per band
    (``(B,N,3,H,W)``); the donor's band ``i`` still feeds band ``i``.
    """
    if per_band:
        idx = torch.randint(0, len(dataset), (n_samples, num_bands))
        images = torch.stack([dataset[int(j)][0] for j in idx.reshape(-1)])
        images = images.view(n_samples, num_bands, *images.shape[1:])
    else:
        idx = torch.randint(0, len(dataset), (n_samples,))
        images = torch.stack([dataset[int(j)][0] for j in idx])
    return images.to(device, non_blocking=True)


def train_one_epoch(model, loader, device, optimizer, seg_loss, cfg):
    model.train()
    running_total = 0.0
    running_sup = 0.0
    running_ce = 0.0
    running_dice = 0.0
    running_imp = 0.0
    running_load = 0.0
    mix_amplitude = bool(cfg.get('moe_mix_amplitude', True))
    multi_partner = bool(cfg.get('moe_multi_partner_image', False))

    for images, masks, bbox in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        bbox = bbox.to(device, non_blocking=True)

        partner = None
        if mix_amplitude:
            partner = _partner_batch(loader.dataset, images.shape[0], device,
                                     per_band=multi_partner,
                                     num_bands=cfg['moe_num_bands'])

        optimizer.zero_grad()
        outputs = model(images, multimask_output=False,
                        image_size=images.shape[-1], bbox_input=bbox,
                        partner_image=partner)
        loss_sup, loss_ce_, loss_dice_ = seg_loss(outputs['masks'], masks)
        aux = outputs.get('aux') or {}
        loss_imp = aux.get('moe_imp_loss')
        loss_load = aux.get('moe_load_loss')
        loss = loss_sup
        if loss_imp is not None:
            loss = loss + loss_imp
        if loss_load is not None:
            loss = loss + loss_load

        if not torch.isfinite(loss):
            print(f'  [warn] non-finite loss ({loss.item()}); skipping batch')
            optimizer.zero_grad(set_to_none=True)
            continue

        loss.backward()
        optimizer.step()

        running_total += loss.item()
        running_sup += loss_sup.item()
        running_ce += loss_ce_.item()
        running_dice += loss_dice_.item()
        running_imp += (loss_imp.detach().item()
                        if loss_imp is not None else 0.0)
        running_load += (loss_load.detach().item()
                         if loss_load is not None else 0.0)

    n = max(len(loader), 1)
    return (running_total / n, running_sup / n, running_ce / n,
            running_dice / n, running_imp / n, running_load / n)


@torch.no_grad()
def validate_epoch(model, loader, device):
    """Validate with loss only (no segmentation metrics)."""
    model.eval()
    running_total = 0.0
    running_sup = 0.0

    for images, masks, bbox in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        bbox = bbox.to(device, non_blocking=True)

        outputs = model(images, multimask_output=False,
                        image_size=images.shape[-1], bbox_input=bbox)
        probs = torch.sigmoid(outputs['masks'].float())
        sup = (loss_ce(probs, masks) + loss_dice(probs, masks)) / 2
        running_total += sup.item()
        running_sup += sup.item()

    n = max(len(loader), 1)
    return running_total / n, running_sup / n


def train_sam_novel3(model, train_loader, val_loader, device, cfg):
    model_dir = cfg['model_dir']
    prefix = cfg['prefix']
    n_epochs = cfg['n_epochs']
    base_lr = cfg['base_lr']
    patience = cfg.get('patience', 20)

    os.makedirs(model_dir, exist_ok=True)
    best_path = os.path.join(model_dir, f'{prefix}_best.pth')
    last_path = os.path.join(model_dir, f'{prefix}_last.pth')

    seg_loss = SegLoss()
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=base_lr, betas=(0.9, 0.999), weight_decay=0.1)

    best_val_total = float('inf')
    epochs_no_improve = 0
    start_time = time.time()
    epoch_times = []

    for epoch in range(1, n_epochs + 1):
        epoch_start = time.time()
        print(f'Epoch [{epoch}/{n_epochs}]')
        sys.stdout.flush()

        (train_total, train_sup, train_ce, train_dice,
         train_imp, train_load) = train_one_epoch(
            model, train_loader, device, optimizer, seg_loss, cfg)
        val_total, val_sup = validate_epoch(model, val_loader, device)

        is_best = val_total < best_val_total
        prev_str = (f'{best_val_total:.4f}'
                    if best_val_total != float('inf') else 'N/A')
        if is_best:
            best_val_total = val_total
            epochs_no_improve = 0
            save_checkpoint(model, best_path,
                            protected_path=cfg.get('checkpoint'))
        else:
            epochs_no_improve += 1

        epoch_time = time.time() - epoch_start
        epoch_times.append(epoch_time)
        elapsed = time.time() - start_time
        avg_time = sum(epoch_times) / len(epoch_times)
        remaining = avg_time * (n_epochs - epoch)

        print(f'  Train Loss: {train_total:.4f} | '
              f'Sup: {train_sup:.4f} | '
              f'CE: {train_ce:.4f} | Dice: {train_dice:.4f} | '
              f'L_imp: {train_imp:.4f} | L_load: {train_load:.4f}')
        print(f'  Val Loss: {val_total:.4f} | Val Sup: {val_sup:.4f} | '
              f'Best Val Loss: {best_val_total:.4f}')
        print(f'  Lr: {base_lr:.6f}')
        print(f'  Time: {format_duration(epoch_time)} | '
              f'Avg: {format_duration(avg_time)} | '
              f'Elapsed: {format_duration(elapsed)} | '
              f'Remaining: {format_duration(remaining)}')
        if is_best:
            print(f'  >>> New Best Validation Loss | Previous: {prev_str} | '
                  f'Current : {val_total:.4f}')
        if patience > 0:
            print(f'  Early stopping patience: {epochs_no_improve}/{patience}')
        sys.stdout.flush()

        if patience > 0 and epochs_no_improve >= patience:
            print(f'  >>> Early stopping triggered after {epochs_no_improve} '
                  f'epochs without improvement')
            break

    if cfg.get('save_last_epoch', False):
        save_checkpoint(model, last_path,
                        protected_path=cfg.get('checkpoint'))
        print(f'Last epoch weights saved (filename: {os.path.basename(last_path)}) '
              f'-> {last_path}')
    print(f'\nSAM-novel3 training complete. Best Val Loss: {best_val_total:.4f}')
    sys.stdout.flush()
    return best_val_total
