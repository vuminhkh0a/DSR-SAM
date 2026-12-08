"""Shared runner for the SAM-novel2 hyperparameter study.

One source -> train on source train split -> validate on source val split
-> test on the source test split first, then the two other domains.

One log + one results JSON are written per seed.  One weight file per seed is
kept and overwritten after every case/source.

``SHUFFLE_BANDS=1`` turns on the band shuffle (``moe_shuffle_bands=True``) and
prefixes every output name with ``shuffleTrue`` (weights, result rows and the
results/log/best files), so a shuffle study never mixes with a plain one.
"""
import glob
import os
import sys

import torch

from utils.seed import set_seed
from utils.env import get_device
from utils.sequential_training import SequentialDomainRunner, cleanup_resources
from utils.checkpoint import load_trainable
from DG.sam_novel2.data import (
    get_sam_novel2_loaders, DATASET_COMBOS, combo_runs)
from DG.sam_novel2.model import build_sam_novel2
from DG.sam_novel2.train import train_sam_novel2
from DG.sam_novel2.test import test_sam_novel2_on_target

# Band-shuffle study switch.  Read once at import; the orchestrator passes the
# same value to every child process.
SHUFFLE_BANDS = os.environ.get('SHUFFLE_BANDS', '0') == '1'
NAME_PREFIX = 'shuffleTrue_' if SHUFFLE_BANDS else ''


def get_base_config(seed, weight_dir):
    return {
        'image_size': 256,
        'batch_size': 8,
        'num_workers': 4,
        'pin_memory': True,
        'device': get_device(),

        'seed': seed,
        'n_epochs': 100,
        'base_lr': 0.0005,
        'patience': 20,

        'num_classes': 1,
        'rank': 8,
        'out_hw': 256,

        'lmd_load': 0.0,
        'lmd_imp': 0.0,

        'prompt_method': os.environ.get('PROMPT_METHOD', 'gt'),
        'prompt_yolo_size': os.environ.get('PROMPT_YOLO_SIZE', 'm'),
        'phase': 'train',
        'save_last_epoch': False,

        'checkpoint': 'weights/sam/sam_vit_b_01ec64.pth',

        'fa_rank': 4,
        'moe_num_experts': 24,
        'moe_top_k': 3,
        'moe_filter_type': 'gaussian',
        'moe_filter_mode': 'select',
        'moe_patch_size': 16,
        'moe_patch_out_channels': 768,
        'moe_patch_shared': False,
        'moe_pos_embed_shared': False,
        'moe_expert_hidden': 1024,
        'moe_noise_train_only': True,
        'moe_cv_eps': 1e-10,
        'moe_shuffle_bands': SHUFFLE_BANDS,

        'name_prefix': NAME_PREFIX,
        'model_dir': weight_dir,
    }


def _remove_previous_weights(weight_dir, seed, keep=None, name_prefix=''):
    """Delete a seed's checkpoints, optionally sparing one file.

    ``name_prefix`` scopes the glob so a ``shuffleTrue_`` study never deletes
    the plain study's checkpoints of the same seed.
    """
    keep_abs = os.path.abspath(keep) if keep else None
    pattern = os.path.join(
        weight_dir, f'{name_prefix}sam_novel2_seed{seed}_*.pth')
    for path in glob.glob(pattern):
        if keep_abs is not None and os.path.abspath(path) == keep_abs:
            continue
        try:
            os.remove(path)
        except OSError:
            pass


def _remove_file(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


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


def _selected_cases(cases):
    raw = os.environ.get('SAM_NOVEL2_CASES')
    if not raw:
        return list(cases)
    wanted = [x.strip() for x in raw.split(',') if x.strip()]
    by_tag = {c['tag']: c for c in cases}
    unknown = [x for x in wanted if x not in by_tag]
    if unknown:
        raise SystemExit(f'Unknown case tag(s): {unknown}. '
                         f'Choose from {list(by_tag)[:10]} ...')
    return [by_tag[x] for x in wanted]


def run_one_case(case_idx, n_cases, combo, source, targets, case, base_cfg,
                 runner, results_file):
    cfg = dict(base_cfg)
    cfg.update(case)
    seed = cfg['seed']
    tag = cfg['tag']
    name_prefix = cfg.get('name_prefix', '')
    set_seed(seed)
    cfg['model_dir'] = base_cfg['model_dir']
    cfg['prefix'] = (f'{name_prefix}sam_novel2_seed{seed}_s_{source}'
                     f'_t_all_{tag}')
    best_path = os.path.join(cfg['model_dir'], f'{cfg["prefix"]}_best.pth')

    print(f'\n{"=" * 70}')
    print(f'CASE {case_idx:03d}/{n_cases:03d} [{combo}/{source}]: {tag}')
    print(f'  fft_branch={cfg["use_fft_branch"]} fa={cfg["use_fa"]} '
          f'moe={cfg["use_moe"]} fusion={cfg["fusion_mode"]}')
    print(f'  filter={cfg["moe_filter_type"]}/{cfg["moe_filter_mode"]} '
          f'bands={cfg["moe_num_experts"]} '
          f'shuffle_bands={cfg["moe_shuffle_bands"]}')
    print(f'  lmd_imp={cfg.get("lmd_imp", 0.0)} '
          f'lmd_load={cfg.get("lmd_load", 0.0)}')
    print(f'  Source: {source} | Targets: {", ".join(targets)}')
    print(f'  Weight file (per seed, overwritten): {best_path}')
    print(f'{"=" * 70}')
    sys.stdout.flush()

    # Remove only this run's stale checkpoint; keep the previous case's weight
    # until this case has finished training and testing.
    _remove_file(best_path)

    with runner.domain_context():
        device = cfg['device']
        model = build_sam_novel2(
            checkpoint=cfg['checkpoint'],
            image_size=cfg['image_size'], num_classes=cfg['num_classes'],
            rank=cfg['rank'], out_hw=cfg['out_hw'],
            use_fft_branch=cfg['use_fft_branch'], use_fa=cfg['use_fa'],
            use_moe=cfg['use_moe'], fusion_mode=cfg['fusion_mode'],
            fa_rank=cfg['fa_rank'],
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
            moe_cv_eps=cfg['moe_cv_eps'],
            moe_shuffle_bands=cfg['moe_shuffle_bands'],
        ).to(device)

        params = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters()
                        if p.requires_grad)
        print(f'  Params: {params / 1e6:.3f}M '
              f'(trainable: {trainable / 1e6:.3f}M)')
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
            result_name = (f'{name_prefix}sam_novel2_seed{seed}_s_{source}'
                           f'_t_{target}_{tag}')
            metrics = test_sam_novel2_on_target(
                model, target, device,
                image_size=cfg['image_size'], batch_size=cfg['batch_size'],
                num_workers=cfg['num_workers'], pin_memory=cfg['pin_memory'],
                source_name=source,
                write_results=True, weight_tag='best',
                prompt_method=cfg['prompt_method'],
                yolo_size=cfg['prompt_yolo_size'],
                results_file=results_file, result_name=result_name,
            )
            print(f'  [TEST] {result_name} | Dice: {metrics[0]:.2f} | '
                  f'IoU: {metrics[1]:.2f} | Prec: {metrics[2]:.2f} | '
                  f'Rec: {metrics[3]:.2f} | HD95: {metrics[4]:.2f}')
            sys.stdout.flush()

        # This case is trained and tested; only now drop the older weight.
        _remove_previous_weights(cfg['model_dir'], seed, keep=best_path,
                                 name_prefix=name_prefix)


def run_study(study, cases, seed, results_file, weight_dir):
    cfg = get_base_config(seed, weight_dir)
    if os.environ.get('SAM_NOVEL2_EPOCHS'):
        cfg['n_epochs'] = int(os.environ['SAM_NOVEL2_EPOCHS'])

    os.makedirs(weight_dir, exist_ok=True)
    os.makedirs(os.path.dirname(results_file) or '.', exist_ok=True)

    # Fresh per-seed results unless resuming.  Without this, rows from an
    # older grid or a crashed partial run stay in the JSON and can be picked
    # by select_best.
    resume = os.environ.get('SAM_NOVEL2_RESUME', '0') == '1'
    if not resume:
        _remove_file(results_file)

    cases = _selected_cases(cases)
    combos = _selected_combos()
    selected_sources = _selected_sources()
    device = torch.device(cfg['device'])
    runner = SequentialDomainRunner(device=device)

    print(f'\n{"#" * 70}')
    print(f'# SAM-novel2 {study.upper()} STUDY')
    print(f'# cases     : {len(cases)}')
    print(f'# combos    : {combos}')
    print(f'# seed      : {seed}')
    print(f'# epochs    : {cfg["n_epochs"]}')
    print(f'# patience  : {cfg["patience"]}')
    print(f'# shuffle   : {cfg["moe_shuffle_bands"]}')
    print(f'# results   : {results_file}')
    print(f'# weight dir: {weight_dir} (one file per seed, overwritten)')
    print(f'{"#" * 70}')
    sys.stdout.flush()

    for combo in combos:
        for case_idx, case in enumerate(cases, start=1):
            for source, targets in combo_runs(combo):
                if (selected_sources is not None
                        and source not in selected_sources):
                    continue
                cleanup_resources(device)
                run_one_case(case_idx, len(cases), combo, source, targets,
                             case, cfg, runner, results_file)

    print(f'\n{"=" * 70}')
    print(f'SAM-novel2 {study.upper()} COMPLETE')
    print(f'Results: {results_file}')
    print(f'{"=" * 70}')
    sys.stdout.flush()
