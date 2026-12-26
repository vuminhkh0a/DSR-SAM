"""SAM-novel3 full-model entry point (SAM + MBPFMoE + FA + two-way attention).

Runs the full model with all novel modules enabled on all selected dataset
combos.  Each seed process trains on one source at a time, tests in-domain
first and then the other domains of the same combo, and keeps only ONE weight
file per seed (overwritten after every source) to save memory.

Usage (from y_DG/):
    SEED=42 python3 -u -m DG.sam_novel3.main
    SEED=42 SAM_NOVEL3_EPOCHS=1 SAM_NOVEL3_COMBOS=ovarian \
        SAM_NOVEL3_SOURCES=OTU python3 -u -m DG.sam_novel3.main
"""
import glob
import os
import sys

import torch

from utils.seed import set_seed
from utils.env import get_device
from utils.sequential_training import SequentialDomainRunner, cleanup_resources
from utils.checkpoint import load_trainable
from DG.sam_novel3.data import (
    get_sam_novel3_loaders, DATASET_COMBOS, DEFAULT_COMBOS, combo_runs)
from DG.sam_novel3.model import build_sam_novel3
from DG.sam_novel3.train import train_sam_novel3
from DG.sam_novel3.test import test_sam_novel3_on_target

ENV_SEED = int(os.environ.get('SEED', 42))
set_seed(ENV_SEED)

RESULTS_FILE = os.environ.get(
    'SAM_NOVEL3_RESULTS_FILE',
    f'logs_results/results_sam_novel3_seed{ENV_SEED}.json')
RUN_TAG = os.environ.get('SAM_NOVEL3_RUN_TAG', 'fa_moe_twa')
WEIGHT_DIR = os.environ.get('SAM_NOVEL3_WEIGHT_DIR',
                            os.path.join('weights', 'sam_novel3'))


def _remove_previous_weights(seed):
    pattern = os.path.join(WEIGHT_DIR, f'sam_novel3_seed{seed}_*.pth')
    for path in glob.glob(pattern):
        try:
            os.remove(path)
        except OSError:
            pass


def run_single_source(combo, source, targets, cfg, runner):
    cfg = dict(cfg)
    seed = cfg['seed']
    set_seed(seed)
    cfg['model_dir'] = WEIGHT_DIR
    cfg['prefix'] = f'sam_novel3_seed{seed}_{RUN_TAG}'
    best_path = os.path.join(cfg['model_dir'], f'{cfg["prefix"]}_best.pth')

    print(f'\n{"=" * 70}')
    print('TRAINING')
    print(f'Combo: {combo}')
    print(f'Backbone: vit_b + LoRA (rank {cfg["rank"]})')
    print(f'Fusion: {RUN_TAG} | filter={cfg["moe_filter_type"]}/'
          f'{cfg["moe_filter_mode"]}')
    print(f'MoE: N_band={cfg["moe_num_bands"]} '
          f'N_expert={cfg["moe_num_experts"]} K={cfg["moe_top_k"]} '
          f'imp_w={cfg["moe_imp_weight"]} load_w={cfg["moe_load_weight"]} '
          f'mix_amplitude={cfg["moe_mix_amplitude"]}')
    print(f'Two-way attention: {cfg["use_two_way_fusion"]}')
    print(f'Source: {source}')
    print(f'Targets (in-domain first): {", ".join(targets)}')
    print(f'{"=" * 70}')
    sys.stdout.flush()

    _remove_previous_weights(seed)

    with runner.domain_context():
        device = cfg['device']

        model = build_sam_novel3(
            checkpoint=cfg['checkpoint'],
            image_size=cfg['image_size'], num_classes=cfg['num_classes'],
            rank=cfg['rank'], out_hw=cfg['out_hw'],
            use_fft_branch=cfg['use_fft_branch'], use_fa=cfg['use_fa'],
            use_moe=cfg['use_moe'], fusion_mode=cfg['fusion_mode'],
            fa_rank=cfg['fa_rank'],
            use_two_way_fusion=cfg['use_two_way_fusion'],
            moe_num_bands=cfg['moe_num_bands'],
            moe_num_experts=cfg['moe_num_experts'],
            moe_top_k=cfg['moe_top_k'],
            moe_filter_type=cfg['moe_filter_type'],
            moe_filter_mode=cfg['moe_filter_mode'],
            moe_patch_size=cfg['moe_patch_size'],
            moe_patch_out_channels=cfg['moe_patch_out_channels'],
            moe_patch_shared=cfg['moe_patch_shared'],
            moe_pos_embed_shared=cfg['moe_pos_embed_shared'],
            moe_expert_hidden=cfg['moe_expert_hidden'],
            moe_noise_train_only=cfg['moe_noise_train_only'],
            moe_mix_amplitude=cfg['moe_mix_amplitude'],
            moe_multi_partner_image=cfg['moe_multi_partner_image'],
            moe_imp_weight=cfg['moe_imp_weight'],
            moe_load_weight=cfg['moe_load_weight'],
            unfreeze_prompt_encoder=cfg.get('unfreeze_prompt_encoder', True),
        ).to(device)

        params = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f'\nModel params: {params/1e6:.3f}M '
              f'(trainable: {trainable/1e6:.3f}M)')
        sys.stdout.flush()

        if cfg['phase'] == 'train':
            train_loader, val_loader = get_sam_novel3_loaders(
                source, image_size=cfg['image_size'],
                batch_size=cfg['batch_size'], num_workers=cfg['num_workers'],
                pin_memory=cfg['pin_memory'],
                prompt_method=cfg['prompt_method'],
                yolo_size=cfg['prompt_yolo_size'],
            )
            runner.register_loaders(train_loader)
            runner.register_loaders(val_loader)
            train_sam_novel3(model, train_loader, val_loader, device, cfg)
            runner.destroy_loaders()

        if not os.path.exists(best_path):
            print(f'\nNo best checkpoint found at {best_path}')
            return
        print(f'\nBest weight is loaded: {best_path}')
        sys.stdout.flush()
        load_trainable(model, best_path, device)

        for target in targets:
            print(f'\n{"=" * 70}')
            print('TESTING')
            print(f'Source: {source}')
            print(f'Target: {target}'
                  + (' (in-domain)' if target == source else ' (out-of-domain)'))
            result_name = f'sam_novel3_seed{seed}_s_{source}_t_{target}_{RUN_TAG}'
            test_sam_novel3_on_target(
                model, target, device,
                image_size=cfg['image_size'], batch_size=cfg['batch_size'],
                num_workers=cfg['num_workers'], pin_memory=cfg['pin_memory'],
                source_name=source,
                write_results=True, weight_tag='best',
                prompt_method=cfg['prompt_method'],
                yolo_size=cfg['prompt_yolo_size'],
                results_file=RESULTS_FILE, result_name=result_name,
            )
        print(f'{"=" * 70}')


CONFIG = {
    'image_size': 256,
    'batch_size': 8,
    'num_workers': 4,
    'pin_memory': True,
    'device': get_device(),

    'seed': ENV_SEED,
    'n_epochs': 100,
    'base_lr': 0.0005,
    'patience': 20,

    'num_classes': 1,
    'rank': 8,
    'out_hw': 256,

    'prompt_method': os.environ.get('PROMPT_METHOD', 'gt'),
    'prompt_yolo_size': os.environ.get('PROMPT_YOLO_SIZE', 'm'),
    'unfreeze_prompt_encoder': True,
    'phase': 'train',
    'save_last_epoch': False,

    'checkpoint': 'weights/sam/sam_vit_b_01ec64.pth',

    # ---- MBPFMoE + FA + two-way attention ----
    'use_fft_branch': True,
    'use_fa': True,
    'use_moe': True,
    'use_two_way_fusion': True,
    'fusion_mode': 'all',
    'fa_rank': 4,
    'moe_num_bands': 24,
    'moe_num_experts': 4,
    'moe_top_k': 3,
    'moe_filter_type': 'gaussian',
    'moe_filter_mode': 'select',
    'moe_patch_size': 16,
    'moe_patch_out_channels': 768,
    'moe_patch_shared': False,
    'moe_pos_embed_shared': False,
    'moe_expert_hidden': 1024,
    'moe_noise_train_only': True,
    'moe_imp_weight': 0.1,
    'moe_load_weight': 0.1,
    # Train-only band-wise amplitude mixup (phase kept).
    'moe_mix_amplitude': True,
    # True : one random training image per band (band i <-> donor band i).
    # False: one random training image per sample, reused for every band.
    # Defaults to the single-donor behaviour; SAM_NOVEL3_MULTI_PARTNER=1
    # selects the per-band variant in main.py.
    'moe_multi_partner_image':
        os.environ.get('SAM_NOVEL3_MULTI_PARTNER', '0') == '1',

    'model_dir': WEIGHT_DIR,
}


def _selected_combos():
    raw = os.environ.get('SAM_NOVEL3_COMBOS')
    if not raw:
        return list(DEFAULT_COMBOS)
    wanted = [x.strip().lower() for x in raw.split(',') if x.strip()]
    unknown = [x for x in wanted if x not in DATASET_COMBOS]
    if unknown:
        raise SystemExit(f'Unknown combo(s): {unknown}. '
                         f'Choose from {list(DATASET_COMBOS)}')
    return wanted


def _selected_sources():
    raw = os.environ.get('SAM_NOVEL3_SOURCES')
    if not raw:
        return None
    return {x.strip().upper() for x in raw.split(',') if x.strip()}


def main():
    cfg = dict(CONFIG)
    if os.environ.get('SAM_NOVEL3_EPOCHS'):
        cfg['n_epochs'] = int(os.environ['SAM_NOVEL3_EPOCHS'])
    if os.environ.get('SAM_NOVEL3_PATIENCE'):
        cfg['patience'] = int(os.environ['SAM_NOVEL3_PATIENCE'])

    os.makedirs(WEIGHT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(RESULTS_FILE) or '.', exist_ok=True)

    selected_sources = _selected_sources()
    device = torch.device(cfg['device'])
    runner = SequentialDomainRunner(device=device)

    print(f'\n{"#" * 70}')
    print('# SAM-novel3 FULL MODEL (fa_moe_twa)')
    print(f'# results   : {RESULTS_FILE}')
    print(f'# seed      : {cfg["seed"]}')
    print(f'# epochs    : {cfg["n_epochs"]}')
    print(f'# weight dir: {WEIGHT_DIR} (one file per seed, overwritten)')
    print(f'{"#" * 70}')
    sys.stdout.flush()

    for combo in _selected_combos():
        for source, targets in combo_runs(combo):
            if selected_sources is not None and source not in selected_sources:
                continue
            cleanup_resources(device)
            run_single_source(combo, source, targets, cfg, runner)

    print(f'\n{"=" * 70}')
    print('SAM-novel3 FULL MODEL COMPLETE')
    print(f'Results: {RESULTS_FILE}')
    print(f'{"=" * 70}')
    sys.stdout.flush()


if __name__ == '__main__':
    main()
