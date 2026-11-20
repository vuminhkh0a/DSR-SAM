"""SAM-novel1 entry point.

SAM ViT-B + LoRA rank 16 with a ResNet18 (ImageNet1k) dual branch and four
Cross Attention Modules after the 2nd/5th/8th/11th SAM blocks.  The mask
decoder uses MA-SAM-style progressive upsampling to produce 256x256 masks
directly (``out_hw=256``), so no post-processing interpolation is used.
Training uses CE + Dice only (no EMA, KD, CKA or auxiliary loss).

Single-source DG: trains on ONE source domain, then evaluates in-domain first
and the two held-out domains afterwards.  ``run.sh`` launches one process per
seed (42, 0, 100); each process runs all three sources sequentially and writes
its own log, results file and checkpoints.
"""
import os
import sys

import torch

from utils.seed import set_seed
from utils.env import get_device
from utils.sequential_training import SequentialDomainRunner, cleanup_resources
from utils.checkpoint import load_trainable
from utils import metrics as metrics_utils
from DG.sam_novel1.data import get_sam_novel1_loaders
from DG.sam_novel1.model import build_sam_novel1
from DG.sam_novel1.train import train_sam_novel1
from DG.sam_novel1.test import test_sam_novel1_on_target

ENV_SEED = int(os.environ.get('SEED', 42))
set_seed(ENV_SEED)

# Per-process artifacts (run.sh gives each seed its own file).
metrics_utils.RESULT_FILE = os.environ.get('SAM_NOVEL1_RESULTS_FILE',
                                           metrics_utils.RESULT_FILE)
metrics_utils.RESULT_SUFFIX = os.environ.get(
    'SAM_NOVEL1_RESULT_SUFFIX', f'_seed{ENV_SEED}')


def run_single_source(source, targets, cfg, runner):
    cfg = dict(cfg)
    # Reseed per source so a case does not depend on RNG consumed by earlier
    # sources (same reproducibility policy as DSR-SAM2).
    set_seed(cfg.get('seed', ENV_SEED))
    cfg['model_dir'] = 'weights/sam_novel1/'
    cfg['prefix'] = (f'{cfg["model_type"]}_{cfg.get("weight_name_tag", "sam_novel1")}'
                     f'_s_{source}{cfg.get("weight_suffix", "")}')

    print(f'\n{"="*70}')
    print('TRAINING')
    print(f'Backbone: {cfg["model_type"]} + LoRA (rank {cfg["rank"]})')
    print(f'CNN branch: {cfg.get("cnn_backbone", "resnet18")} '
          f'(use_cnn={cfg.get("use_cnn", True)}), '
          f'CAM: {cfg.get("use_cam", True)}, '
          f'LFM: {cfg.get("use_lfm", True)}, gate: {cfg.get("use_gate", True)}')
    print(f'Mask decoder output: {cfg.get("out_hw", 256)}x{cfg.get("out_hw", 256)} '
          f'(progressive upsampling)')
    print(f'Fusion blocks: {cfg["fusion_blocks"]} (0-based)')
    print(f'Source: {source}')
    print(f'Targets (in-domain first): {", ".join(targets)}')
    print(f'{"="*70}')
    sys.stdout.flush()

    with runner.domain_context():
        device = cfg['device']

        model = build_sam_novel1(
            checkpoint=cfg['checkpoint'], model_type=cfg['model_type'],
            image_size=cfg['image_size'], num_classes=cfg['num_classes'],
            rank=cfg['rank'],
            cnn_pretrained=cfg.get('cnn_pretrained', True),
            cnn_backbone=cfg.get('cnn_backbone', 'resnet18'),
            out_hw=cfg.get('out_hw', 256),
            fusion_blocks=cfg.get('fusion_blocks', (1, 4, 7, 10)),
            ca_heads=cfg.get('ca_heads', 12),
            ffn_ratio=cfg.get('ffn_ratio', 4.0),
            se_reduction=cfg.get('se_reduction', 8),
            cbam_reduction=cfg.get('cbam_reduction', 8),
            cbam_spatial_kernel=cfg.get('cbam_spatial_kernel', 7),
            attention_gate_channels=cfg.get('attention_gate_channels'),
            use_cnn=cfg.get('use_cnn', True),
            use_cam=cfg.get('use_cam', True),
            use_lfm=cfg.get('use_lfm', True),
            use_gate=cfg.get('use_gate', True),
            cam_use_csfm_v=cfg.get('cam_use_csfm_v', True),
            cam_use_csfm_c=cfg.get('cam_use_csfm_c', True),
            lfm_use_csfm_v=cfg.get('lfm_use_csfm_v', True),
            lfm_use_csfm_c=cfg.get('lfm_use_csfm_c', True),
        ).to(device)

        params = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f'\nModel params: {params/1e6:.3f}M '
              f'(trainable: {trainable/1e6:.3f}M)')
        sys.stdout.flush()

        if cfg['phase'] == 'train':
            train_loader, val_loader = get_sam_novel1_loaders(
                source, image_size=cfg['image_size'],
                batch_size=cfg['batch_size'], num_workers=cfg['num_workers'],
                pin_memory=cfg['pin_memory'],
                prompt_method=cfg['prompt_method'],
                yolo_size=cfg['prompt_yolo_size'],
            )
            runner.register_loaders(train_loader)
            runner.register_loaders(val_loader)

            train_sam_novel1(model, train_loader, val_loader, device, cfg)
            runner.destroy_loaders()

        # Load best and last checkpoints and evaluate both on the targets.
        best_path = os.path.join(cfg['model_dir'], f'{cfg["prefix"]}_best.pth')
        last_path = os.path.join(cfg['model_dir'], f'{cfg["prefix"]}_last.pth')

        def evaluate(weight_path, weight_tag):
            if not os.path.exists(weight_path):
                print(f'\nNo {weight_tag} checkpoint found at {weight_path}')
                return
            print(f'\n{weight_tag.capitalize()} weight is loaded: {weight_path}')
            sys.stdout.flush()
            load_trainable(model, weight_path, device)
            for target in targets:
                print(f'\n{"="*70}')
                print('TESTING')
                print(f'Source: {source}')
                print(f'Target: {target}'
                      + (' (in-domain)' if target == source else ' (out-of-domain)'))
                print(f'Weight: {weight_tag}')
                test_sam_novel1_on_target(
                    model, target, device,
                    image_size=cfg['image_size'], batch_size=cfg['batch_size'],
                    num_workers=cfg['num_workers'], pin_memory=cfg['pin_memory'],
                    source_name=source, model_type=cfg['model_type'],
                    model_tag=cfg.get('weight_name_tag', 'sam_novel1'),
                    prompt_method=cfg['prompt_method'],
                    yolo_size=cfg['prompt_yolo_size'],
                    write_results=True, weight_tag=weight_tag,
                )
            print(f'{"="*70}')

        evaluate(best_path, 'best')
        if cfg.get('save_last_epoch', False):
            evaluate(last_path, 'last')


CONFIG = {
    'image_size': 256,
    'batch_size': 8,
    'num_workers': 4,
    'pin_memory': True,
    'device': get_device(),  # CUDA_DEVICE from y_DG/.env

    'seed': ENV_SEED,           # RNG seed (reset per source for reproducibility)

    'n_epochs': 5,
    'base_lr': 0.0005,
    'warmup_period': 250,
    'grad_clip_norm': 1.0,
    'patience': 0,              # early stopping disabled

    'num_classes': 1,
    'rank': 16,                 # LoRA rank

    # Prompt boxes: 'gt' -> box_coords/box_coords.json;
    # 'yolov8' -> box_coords/box_coords_yolov8_<prompt_yolo_size>.json
    'prompt_method': os.environ.get('PROMPT_METHOD', 'gt'),
    'prompt_yolo_size': os.environ.get('PROMPT_YOLO_SIZE', 'm'),
    'phase': 'train',
    'save_last_epoch': False,

    'model_type': 'vit_b',
    'checkpoint': 'weights/sam/sam_vit_b_01ec64.pth',

    # ---- SAM-novel1 dual-branch architecture ----
    'cnn_backbone': 'resnet18',      # 'resnet18' (default) or 'resnet50'
    'cnn_pretrained': True,          # ResNet18 IMAGENET1K_V1
    'out_hw': 256,                   # mask-decoder output H=W (MA-SAM progressive upsampling)
    # 1-based paper blocks 2/5/8/11 -> 0-based encoder indices 1/4/7/10.
    'fusion_blocks': (1, 4, 7, 10),
    'ca_heads': 12,                  # cross-attention heads
    'ffn_ratio': 4.0,                # FFN hidden = 4 * 768
    'se_reduction': 8,               # CSFM ViT SE ratio
    'cbam_reduction': 8,             # CSFM CNN CBAM ratio
    'cbam_spatial_kernel': 7,        # CBAM spatial-attention kernel
    'attention_gate_channels': None, # None -> F_int = C

    # ---- Tier-1 ablation switches (full model defaults) ----
    'use_cnn': True,                 # False -> plain SAM + LoRA
    'use_cam': True,
    'use_lfm': True,
    'use_gate': True,                # False -> C_next = C_fil
    'cam_use_csfm_v': True,
    'cam_use_csfm_c': True,
    'lfm_use_csfm_v': True,
    'lfm_use_csfm_c': True,

    # Saved artifacts: weights/sam_novel1/<model_type>_<tag>_s_<src><suffix>*
    'weight_name_tag': 'sam_novel1_r18_r16_x16',
    'weight_suffix': os.environ.get('SAM_NOVEL1_WEIGHT_SUFFIX', f'_seed{ENV_SEED}'),
}

DATASETS = ['OTU', 'OVATUS', 'USOVA']

# In-domain first, then the two held-out domains.
SINGLE_SOURCE_RUNS = [
    ('OTU', ['OTU', 'OVATUS', 'USOVA']),
    ('OVATUS', ['OVATUS', 'OTU', 'USOVA']),
    ('USOVA', ['USOVA', 'OTU', 'OVATUS']),
]


if __name__ == '__main__':
    runs = SINGLE_SOURCE_RUNS
    if os.environ.get('SAM_NOVEL1_RUNS'):
        runs = [r for r in SINGLE_SOURCE_RUNS
                if r[0] in os.environ['SAM_NOVEL1_RUNS'].split(',')]

    n_epochs = CONFIG['n_epochs']
    if os.environ.get('SAM_NOVEL1_EPOCHS'):
        n_epochs = int(os.environ['SAM_NOVEL1_EPOCHS'])
    CONFIG['n_epochs'] = n_epochs

    device = torch.device(CONFIG['device'])
    runner = SequentialDomainRunner(device=device)

    for source, targets in runs:
        cleanup_resources(device)
        run_single_source(source, targets, CONFIG, runner)
