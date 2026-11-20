"""SAM-novel2 ablation study.

Four cases:
    sam        : plain SAM + LoRA r=8 + upconv x4
    fa_fft     : SAM + FA + one full-spectrum FFT branch (patch + position
                 embedding, no MoE)
    moe_last   : SAM + MBPFMoE with the raw f_moe added at the last ViT block
    fa_moe     : SAM + FA + MBPFMoE (full model)

Disk policy: one weight file per seed, deleted before the next case/source.
Results are written per seed with exact case names.

Usage (from y_DG/):
    SEED=42 python3 -u -m DG.sam_novel2.main_a
    SEED=42 SAM_NOVEL2_CASES=sam SAM_NOVEL2_COMBOS=ovarian \
        SAM_NOVEL2_SOURCES=OTU SAM_NOVEL2_EPOCHS=1 \
        python3 -u -m DG.sam_novel2.main_a
"""
import glob
import os
import sys

import torch

from utils.seed import set_seed
from utils.env import get_device
from utils.sequential_training import SequentialDomainRunner, cleanup_resources
from utils.checkpoint import load_trainable
from DG.sam_novel2.data import get_sam_novel2_loaders, DATASET_COMBOS, combo_runs
from DG.sam_novel2.model import build_sam_novel2
from DG.sam_novel2.train import train_sam_novel2
from DG.sam_novel2.test import test_sam_novel2_on_target

ENV_SEED = int(os.environ.get('SEED', 42))
set_seed(ENV_SEED)

RESULTS_FILE = os.environ.get(
    'SAM_NOVEL2_RESULTS_FILE',
    f'logs_results/results_sam_novel2_seed{ENV_SEED}.json')
WEIGHT_DIR = os.environ.get('SAM_NOVEL2_WEIGHT_DIR',
                            os.path.join('weights', 'sam_novel2'))

CASES = [
    {
        'tag': 'sam',
        'use_fft_branch': False,
        'use_fa': False,
        'use_moe': False,
        'fusion_mode': 'all',
        'moe_num_experts': 8,
        'moe_filter_type': 'ideal',
        'moe_filter_mode': 'neglect',
    },
    {
        'tag': 'fa_fft',
        'use_fft_branch': True,
        'use_fa': True,
        'use_moe': False,
        'fusion_mode': 'all',
        'moe_num_experts': 1,
        'moe_filter_type': 'ideal',
        'moe_filter_mode': 'select',
    },
    {
        'tag': 'moe_last',
        'use_fft_branch': True,
        'use_fa': False,
        'use_moe': True,
        'fusion_mode': 'last',
        'moe_num_experts': 8,
        'moe_filter_type': 'ideal',
        'moe_filter_mode': 'neglect',
    },
    {
        'tag': 'fa_moe',
        'use_fft_branch': True,
        'use_fa': True,
        'use_moe': True,
        'fusion_mode': 'all',
        'moe_num_experts': 8,
        'moe_filter_type': 'ideal',
        'moe_filter_mode': 'neglect',
    },
]


def _remove_previous_weights(seed):
    pattern = os.path.join(WEIGHT_DIR, f'sam_novel2_seed{seed}_*.pth')
    for path in glob.glob(pattern):
        try:
            os.remove(path)
        except OSError:
            pass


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
        'patience': 0,

        'num_classes': 1,
        'rank': 8,
        'out_hw': 256,

        'lmd_load': 0.1,
        'lmd_imp': 0.1,

        'prompt_method': os.environ.get('PROMPT_METHOD', 'gt'),
        'prompt_yolo_size': os.environ.get('PROMPT_YOLO_SIZE', 'm'),
        'phase': 'train',
        'save_last_epoch': False,

        'model_type': 'vit_b',
        'checkpoint': 'weights/sam/sam_vit_b_01ec64.pth',

        'fa_rank': 4,
        'moe_top_k': 2,
        'moe_butterworth_order': 4,
        'reverse': False,
        'moe_fft_norm': 'ortho',
        'moe_fftshift': True,
        'moe_use_log_magnitude': True,
        'moe_use_phase': True,
        'moe_patch_size': 16,
        'moe_patch_out_channels': 768,
        'moe_patch_shared': False,
        'moe_pos_embed_shared': False,
        'moe_expert_hidden': 1024,
        'moe_noise_train_only': True,
        'moe_cv_eps': 1e-10,

        'model_dir': WEIGHT_DIR,
    }


def run_one_case(case_idx, n_cases, combo, source, targets, case, base_cfg, runner):
    cfg = dict(base_cfg)
    cfg.update(case)
    seed = cfg['seed']
    tag = cfg['tag']
    set_seed(seed)
    cfg['model_dir'] = WEIGHT_DIR
    cfg['prefix'] = f'sam_novel2_seed{seed}_s_{source}_t_all_{tag}'
    best_path = os.path.join(cfg['model_dir'], f'{cfg["prefix"]}_best.pth')

    print(f'\n{"=" * 70}')
    print(f'ABLATION CASE {case_idx:02d}/{n_cases:02d} [{combo}/{source}]: {tag}')
    print(f'  fft_branch={cfg["use_fft_branch"]} fa={cfg["use_fa"]} '
          f'moe={cfg["use_moe"]} fusion={cfg["fusion_mode"]}')
    print(f'  bands={cfg["moe_num_experts"]} filter={cfg["moe_filter_type"]}/'
          f'{cfg["moe_filter_mode"]} reverse={cfg["reverse"]}')
    print(f'  Source: {source} | Targets: {", ".join(targets)}')
    print(f'  Weight file (per seed, overwritten): {best_path}')
    print(f'{"=" * 70}')
    sys.stdout.flush()

    _remove_previous_weights(seed)

    with runner.domain_context():
        device = cfg['device']
        model = build_sam_novel2(
            checkpoint=cfg['checkpoint'], model_type=cfg['model_type'],
            image_size=cfg['image_size'], num_classes=cfg['num_classes'],
            rank=cfg['rank'], out_hw=cfg['out_hw'],
            use_fft_branch=cfg['use_fft_branch'], use_fa=cfg['use_fa'],
            use_moe=cfg['use_moe'], fusion_mode=cfg['fusion_mode'],
            fa_rank=cfg['fa_rank'],
            moe_num_experts=cfg['moe_num_experts'],
            moe_top_k=cfg['moe_top_k'],
            moe_filter_type=cfg['moe_filter_type'],
            moe_filter_mode=cfg['moe_filter_mode'],
            moe_butterworth_order=cfg['moe_butterworth_order'],
            reverse=cfg['reverse'], moe_fft_norm=cfg['moe_fft_norm'],
            moe_fftshift=cfg['moe_fftshift'],
            moe_use_log_magnitude=cfg['moe_use_log_magnitude'],
            moe_use_phase=cfg['moe_use_phase'],
            moe_patch_size=cfg['moe_patch_size'],
            moe_patch_out_channels=cfg['moe_patch_out_channels'],
            moe_patch_shared=cfg['moe_patch_shared'],
            moe_pos_embed_shared=cfg['moe_pos_embed_shared'],
            moe_expert_hidden=cfg['moe_expert_hidden'],
            moe_noise_train_only=cfg['moe_noise_train_only'],
            moe_cv_eps=cfg['moe_cv_eps'],
        ).to(device)

        params = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f'  Params: {params/1e6:.3f}M '
              f'(trainable: {trainable/1e6:.3f}M)')
        sys.stdout.flush()

        train_loader, val_loader = get_sam_novel2_loaders(
            source, image_size=cfg['image_size'],
            batch_size=cfg['batch_size'], num_workers=cfg['num_workers'],
            pin_memory=cfg['pin_memory'],
            prompt_method=cfg['prompt_method'],
            yolo_size=cfg['prompt_yolo_size'],
        )
        runner.register_loaders(train_loader)
        runner.register_loaders(val_loader)
        train_sam_novel2(model, train_loader, val_loader, device, cfg)
        runner.destroy_loaders()

        if not os.path.exists(best_path):
            print(f'  WARNING: weight not found at {best_path}; skipping test.')
            return
        load_trainable(model, best_path, device)

        for target in targets:
            result_name = (f'sam_novel2_seed{seed}_s_{source}'
                           f'_t_{target}_{tag}')
            metrics = test_sam_novel2_on_target(
                model, target, device,
                image_size=cfg['image_size'], batch_size=cfg['batch_size'],
                num_workers=cfg['num_workers'], pin_memory=cfg['pin_memory'],
                source_name=source, model_type=cfg['model_type'],
                write_results=True, weight_tag='best',
                prompt_method=cfg['prompt_method'],
                yolo_size=cfg['prompt_yolo_size'],
                results_file=RESULTS_FILE, result_name=result_name,
            )
            print(f'  [TEST] {result_name} | Dice: {metrics[0]:.2f} | '
                  f'IoU: {metrics[1]:.2f} | Prec: {metrics[2]:.2f} | '
                  f'Rec: {metrics[3]:.2f} | HD95: {metrics[4]:.2f}')
            sys.stdout.flush()


def _selected_combos():
    raw = os.environ.get('SAM_NOVEL2_COMBOS')
    if not raw:
        return list(DATASET_COMBOS)
    wanted = [x.strip().lower() for x in raw.split(',') if x.strip()]
    unknown = [x for x in wanted if x not in DATASET_COMBOS]
    if unknown:
        raise SystemExit(f'Unknown combo(s): {unknown}. '
                         f'Choose from {list(DATASET_COMBOS)}')
    return wanted


def _selected_sources():
    raw = os.environ.get('SAM_NOVEL2_SOURCES')
    if not raw:
        return None
    return {x.strip().upper() for x in raw.split(',') if x.strip()}


def _selected_cases():
    raw = os.environ.get('SAM_NOVEL2_CASES')
    if not raw:
        return list(CASES)
    wanted = [x.strip() for x in raw.split(',') if x.strip()]
    by_tag = {c['tag']: c for c in CASES}
    unknown = [x for x in wanted if x not in by_tag]
    if unknown:
        raise SystemExit(f'Unknown case tag(s): {unknown}. '
                         f'Choose from {list(by_tag)}')
    return [by_tag[x] for x in wanted]


def main():
    cfg = get_base_config()
    if os.environ.get('SAM_NOVEL2_EPOCHS'):
        cfg['n_epochs'] = int(os.environ['SAM_NOVEL2_EPOCHS'])

    os.makedirs(WEIGHT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(RESULTS_FILE) or '.', exist_ok=True)

    cases = _selected_cases()
    selected_sources = _selected_sources()
    device = torch.device(cfg['device'])
    runner = SequentialDomainRunner(device=device)

    print(f'\n{"#" * 70}')
    print('# SAM-novel2 ABLATION STUDY')
    print(f'# cases     : {[c["tag"] for c in cases]}')
    print(f'# combos    : {_selected_combos()}')
    print(f'# seed      : {cfg["seed"]}')
    print(f'# epochs    : {cfg["n_epochs"]}')
    print(f'# results   : {RESULTS_FILE}')
    print(f'# weight dir: {WEIGHT_DIR} (one file per seed, overwritten)')
    print(f'{"#" * 70}')
    sys.stdout.flush()

    for combo in _selected_combos():
        for case_idx, case in enumerate(cases, start=1):
            for source, targets in combo_runs(combo):
                if selected_sources is not None and source not in selected_sources:
                    continue
                cleanup_resources(device)
                run_one_case(case_idx, len(cases), combo, source, targets,
                             case, cfg, runner)

    print(f'\n{"=" * 70}')
    print('SAM-novel2 ABLATION COMPLETE')
    print(f'Results: {RESULTS_FILE}')
    print(f'{"=" * 70}')
    sys.stdout.flush()


if __name__ == '__main__':
    main()
