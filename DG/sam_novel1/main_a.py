"""SAM-novel1 Tier-1 ablation study (main_a.py).

Flexible grid over:
    use_cam, use_lfm, use_gate,
    cam_use_csfm_v, cam_use_csfm_c

LFM is ablated only as ON/OFF.  When LFM is ON, its internal CSFM V/C
filters are fixed ON (``lfm_use_csfm_v=True``, ``lfm_use_csfm_c=True``).

A0 is the plain SAM+LoRA baseline (``use_cnn=False``).  The CNN-branch-
without-CAM variant (A1) is intentionally removed.

Grid modes (``SAM_NOVEL1_GRID``):
    curated (default): 7 named cases
    full: constrained Cartesian product (17 cases)

Fixed Tier-1 factors:
    LoRA rank 16, ResNet18 CNN branch, CAM heads 12, current RM, 4 CAMs at
    1-based blocks 2/5/8/11, MA-SAM-style 256x256 decoder output (out_hw=256),
    LFM CSFM fixed on, 3 seeds via 3 processes, all 3 sources, in-domain first.

Checkpoints (disk-safe):
    ONE shared file per seed process, overwritten after every case:
        weights/sam_novel1/analysis/vit_b_ablation_r18_r16_x16_seed<seed>_best.pth

Usage (from y_DG/):
    SEED=42 python3 -u -m DG.sam_novel1.main_a
    SEED=42 SAM_NOVEL1_GRID=full python3 -u -m DG.sam_novel1.main_a
    SEED=42 SAM_NOVEL1_CASES=A3_full,A3_no_gate python3 -u -m DG.sam_novel1.main_a
    SEED=42 SAM_NOVEL1_DATASETS=OTU SAM_NOVEL1_EPOCHS=1 python3 -u -m DG.sam_novel1.main_a
"""
import itertools
import os
import sys

import numpy as np
import torch

from utils.seed import set_seed
from utils.env import get_device
from utils.sequential_training import SequentialDomainRunner, cleanup_resources
from utils.checkpoint import load_trainable
from utils.metrics import save_results
from utils import metrics as metrics_utils
from DG.sam_novel1.data import get_sam_novel1_loaders
from DG.sam_novel1.model import build_sam_novel1
from DG.sam_novel1.train import train_sam_novel1
from DG.sam_novel1.test import test_sam_novel1_on_target

ENV_SEED = int(os.environ.get('SEED', 42))
set_seed(ENV_SEED)

metrics_utils.RESULT_FILE = os.environ.get(
    'SAM_NOVEL1_RESULTS_FILE',
    f'results_sam_novel1_r18_r16_x16_ablation_seed{ENV_SEED}.json')
metrics_utils.RESULT_SUFFIX = os.environ.get(
    'SAM_NOVEL1_RESULT_SUFFIX', f'_seed{ENV_SEED}')

ALL_DATASETS = ['OTU', 'OVATUS', 'USOVA']
SOURCE_RUNS = [
    ('OTU', ['OTU', 'OVATUS', 'USOVA']),
    ('OVATUS', ['OVATUS', 'OTU', 'USOVA']),
    ('USOVA', ['USOVA', 'OTU', 'OVATUS']),
]

ANALYSIS_DIR = os.path.join('weights', 'sam_novel1', 'analysis')
OVERWRITE_NAME = f'ablation_r18_r16_x16_seed{ENV_SEED}'


def flag(value):
    return 'T' if value else 'F'


def spec_tag(spec):
    """Compact result tag for a switch dictionary."""
    if not spec['use_cnn']:
        return 'A0_sam_lora'
    if not spec['use_cam']:
        return 'A1_cnn_only'
    return '_'.join([
        f"LFM{flag(spec['use_lfm'])}",
        f"CV{flag(spec['cam_use_csfm_v'])}",
        f"CC{flag(spec['cam_use_csfm_c'])}",
        f"G{flag(spec['use_gate'])}",
    ])


def canonicalize(spec):
    """Apply Tier-1 validity constraints; return None for removed A1."""
    s = dict(spec)
    if s['use_cnn'] and not s['use_cam']:
        return None  # A1 removed
    if not s['use_cnn']:
        s['use_cam'] = False
        s['use_lfm'] = False
    if s['use_lfm'] and not s['use_cam']:
        return None
    if not s['use_cam']:
        s.update(
            use_cnn=False, use_lfm=False, use_gate=False,
            cam_use_csfm_v=False, cam_use_csfm_c=False,
            lfm_use_csfm_v=False, lfm_use_csfm_c=False,
        )
    if s['use_lfm']:
        # LFM internal CSFM is not ablated: fixed ON with LFM.
        s['lfm_use_csfm_v'] = True
        s['lfm_use_csfm_c'] = True
    else:
        s['lfm_use_csfm_v'] = False
        s['lfm_use_csfm_c'] = False
    s.setdefault('tag', spec_tag(s))
    return s


def _spec(tag, **kwargs):
    base = dict(
        use_cnn=True, use_cam=True, use_lfm=True, use_gate=True,
        cam_use_csfm_v=True, cam_use_csfm_c=True,
        lfm_use_csfm_v=True, lfm_use_csfm_c=True,
    )
    base.update(kwargs)
    base['tag'] = tag
    return canonicalize(base)


CURATED_VARIANTS = [
    _spec('A0_sam_lora', use_cnn=False),
    _spec('A2_cam', use_lfm=False),
    _spec('A3_full'),
    _spec('A3_cam_no_csfm_v', cam_use_csfm_v=False),
    _spec('A3_cam_no_csfm_c', cam_use_csfm_c=False),
    _spec('A3_cam_no_csfm', cam_use_csfm_v=False, cam_use_csfm_c=False),
    _spec('A3_no_gate', use_gate=False),
]

FULL_AXES = {
    'use_cnn': [True, False],
    'use_cam': [True, False],
    'use_lfm': [False, True],
    'cam_use_csfm_v': [False, True],
    'cam_use_csfm_c': [False, True],
    'use_gate': [False, True],
}


def build_full_grid():
    keys = list(FULL_AXES)
    seen = set()
    grid = []
    for values in itertools.product(*(FULL_AXES[k] for k in keys)):
        spec = canonicalize(dict(zip(keys, values)))
        if spec is None:
            continue
        tag = spec['tag']
        if tag in seen:
            continue
        seen.add(tag)
        grid.append(spec)
    return grid


def get_grid():
    mode = os.environ.get('SAM_NOVEL1_GRID', 'curated').strip().lower()
    if mode == 'curated':
        return [dict(v) for v in CURATED_VARIANTS]
    if mode == 'full':
        return build_full_grid()
    raise SystemExit(f"SAM_NOVEL1_GRID must be 'curated' or 'full', got {mode!r}")


def filter_cases(grid):
    """Optional SAM_NOVEL1_CASES=tag1,tag2 subset filter."""
    raw = os.environ.get('SAM_NOVEL1_CASES')
    if not raw:
        return grid
    wanted = {x.strip() for x in raw.split(',') if x.strip()}
    kept = [s for s in grid if s['tag'] in wanted]
    found = {s['tag'] for s in kept}
    missing = wanted - found
    if missing:
        raise SystemExit(f'Unknown SAM_NOVEL1_CASES tag(s): {sorted(missing)}')
    return kept


def get_runs():
    sel = os.environ.get('SAM_NOVEL1_DATASETS') or os.environ.get('SAM_NOVEL1_RUNS')
    if not sel:
        return SOURCE_RUNS
    sel = [s.strip().upper() for s in sel.replace(',', ' ').split() if s.strip()]
    unknown = [s for s in sel if s not in ALL_DATASETS]
    if unknown:
        raise SystemExit(f'Unknown dataset(s): {unknown}. Choose from {ALL_DATASETS}')
    return [(s, list(ts)) for s, ts in SOURCE_RUNS if s in sel]


def get_base_config():
    return {
        'image_size': 256,
        'batch_size': 8,
        'num_workers': 4,
        'pin_memory': True,
        'device': get_device(),

        'seed': ENV_SEED,
        'n_epochs': 5,
        'base_lr': 0.0005,
        'warmup_period': 250,
        'grad_clip_norm': 1.0,
        'patience': 0,  # early stopping disabled

        'num_classes': 1,
        'rank': 16,

        'prompt_method': os.environ.get('PROMPT_METHOD', 'gt'),
        'prompt_yolo_size': os.environ.get('PROMPT_YOLO_SIZE', 'm'),
        'phase': 'train',
        'save_last_epoch': False,

        'model_type': 'vit_b',
        'checkpoint': 'weights/sam/sam_vit_b_01ec64.pth',

        'cnn_backbone': 'resnet18',
        'cnn_pretrained': True,
        'out_hw': 256,
        'fusion_blocks': (1, 4, 7, 10),
        'ca_heads': 12,
        'ffn_ratio': 4.0,
        'se_reduction': 8,
        'cbam_reduction': 8,
        'cbam_spatial_kernel': 7,
        'attention_gate_channels': None,

        'model_dir': ANALYSIS_DIR,
        'prefix': f'vit_b_{OVERWRITE_NAME}',
    }


def result_name(model_type, tag, source, target):
    return (f'{model_type}_sam_novel1_r18_r16_x16_ablation_{tag}'
            f'_s_{source}_t_{target}_best')


def run_one_case(case_idx, n_cases, spec, source, targets, base_cfg, runner):
    cfg = dict(base_cfg)
    cfg.update(spec)
    # Reseed per case so a case does not depend on RNG consumed earlier.
    set_seed(cfg['seed'])
    tag = cfg['tag']
    model_type = cfg['model_type']
    best_path = os.path.join(cfg['model_dir'], f'{cfg["prefix"]}_best.pth')

    print(f'\n{"=" * 70}')
    print(f'ABLATION CASE {case_idx:02d}/{n_cases:02d} [{source}]: {tag}')
    print(f'  use_cnn={cfg["use_cnn"]} use_cam={cfg["use_cam"]} '
          f'use_lfm={cfg["use_lfm"]} use_gate={cfg["use_gate"]}')
    print(f'  CAM CSFM: V={cfg["cam_use_csfm_v"]} C={cfg["cam_use_csfm_c"]}')
    print(f'  LFM CSFM: V={cfg["lfm_use_csfm_v"]} C={cfg["lfm_use_csfm_c"]}')
    print(f'  Source: {source} | Targets: {", ".join(targets)}')
    print(f'  Weight file (shared, overwritten): {best_path}')
    print(f'{"=" * 70}')
    sys.stdout.flush()

    with runner.domain_context():
        device = cfg['device']
        model = build_sam_novel1(
            checkpoint=cfg['checkpoint'], model_type=model_type,
            image_size=cfg['image_size'], num_classes=cfg['num_classes'],
            rank=cfg['rank'], cnn_pretrained=cfg['cnn_pretrained'],
            cnn_backbone=cfg['cnn_backbone'], out_hw=cfg['out_hw'],
            fusion_blocks=cfg['fusion_blocks'], ca_heads=cfg['ca_heads'],
            ffn_ratio=cfg['ffn_ratio'], se_reduction=cfg['se_reduction'],
            cbam_reduction=cfg['cbam_reduction'],
            cbam_spatial_kernel=cfg['cbam_spatial_kernel'],
            attention_gate_channels=cfg['attention_gate_channels'],
            use_cnn=cfg['use_cnn'], use_cam=cfg['use_cam'],
            use_lfm=cfg['use_lfm'], use_gate=cfg['use_gate'],
            cam_use_csfm_v=cfg['cam_use_csfm_v'],
            cam_use_csfm_c=cfg['cam_use_csfm_c'],
            lfm_use_csfm_v=cfg['lfm_use_csfm_v'],
            lfm_use_csfm_c=cfg['lfm_use_csfm_c'],
        ).to(device)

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

        if not os.path.exists(best_path):
            print(f'  WARNING: shared weight not found at {best_path}; skipping test.')
            return
        load_trainable(model, best_path, device)

        for target in targets:
            metrics = test_sam_novel1_on_target(
                model, target, device,
                image_size=cfg['image_size'], batch_size=cfg['batch_size'],
                num_workers=cfg['num_workers'], pin_memory=cfg['pin_memory'],
                source_name=source, model_type=model_type,
                write_results=False, weight_tag='best',
                prompt_method=cfg['prompt_method'],
                yolo_size=cfg['prompt_yolo_size'],
            )
            name = result_name(model_type, tag, source, target)
            save_results(name, {
                'dice': float(np.round(metrics[0], 2)),
                'iou': float(np.round(metrics[1], 2)),
                'precision': float(np.round(metrics[2], 2)),
                'recall': float(np.round(metrics[3], 2)),
                'hd95': float(np.round(metrics[4], 2)),
            })
            print(f'  [TEST] {name} | Dice: {metrics[0]:.2f} | '
                  f'IoU: {metrics[1]:.2f} | Prec: {metrics[2]:.2f} | '
                  f'Rec: {metrics[3]:.2f} | HD95: {metrics[4]:.2f}')
            sys.stdout.flush()


def main():
    cfg = get_base_config()
    if os.environ.get('SAM_NOVEL1_EPOCHS'):
        cfg['n_epochs'] = int(os.environ['SAM_NOVEL1_EPOCHS'])

    runs = get_runs()
    grid = filter_cases(get_grid())
    device = torch.device(cfg['device'])
    runner = SequentialDomainRunner(device=device)

    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    stale = os.path.join(ANALYSIS_DIR, f'{cfg["prefix"]}_best.pth')
    if os.path.exists(stale):
        os.remove(stale)

    print(f'\n{"#" * 70}')
    print('# SAM-novel1 TIER-1 ABLATION STUDY (main_a)')
    print(f'# grid mode : {os.environ.get("SAM_NOVEL1_GRID", "curated")}')
    print(f'# cases     : {len(grid)} per training domain')
    print(f'# sources   : {[s for s, _ in runs]}')
    print(f'# seeds     : {cfg["seed"]}')
    print(f'# epochs    : {cfg["n_epochs"]}')
    print(f'# weight    : {stale}')
    print(f'# results   : {metrics_utils.RESULT_FILE}')
    print(f'# tags      : {", ".join(s["tag"] for s in grid)}')
    print(f'{"#" * 70}')
    sys.stdout.flush()

    for source, targets in runs:
        for case_idx, spec in enumerate(grid, start=1):
            cleanup_resources(device)
            run_one_case(case_idx, len(grid), spec, source, targets, cfg, runner)

    print(f'\n{"=" * 70}')
    print('SAM-novel1 TIER-1 ABLATION COMPLETE')
    print(f'Results: {metrics_utils.RESULT_FILE}')
    print(f'{"=" * 70}')
    sys.stdout.flush()


if __name__ == '__main__':
    main()
