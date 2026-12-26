"""Shared runner for the SAM-novel3 hyperparameter study.

One source -> train on source train split -> validate on source val split
-> test on the source test split first, then the two other domains.

One log + one results JSON are written per seed.  One weight file per seed is
kept and overwritten after every case/source.
"""
import contextlib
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

        'prompt_method': os.environ.get('PROMPT_METHOD', 'gt'),
        'prompt_yolo_size': os.environ.get('PROMPT_YOLO_SIZE', 'm'),
        'unfreeze_prompt_encoder': True,
        'phase': 'train',
        'save_last_epoch': False,

        'checkpoint': 'weights/sam/sam_vit_b_01ec64.pth',

        'fa_rank': 4,
        'use_two_way_fusion': True,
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
        # Train-only band-wise amplitude mixup (phase kept).  Individual cases
        # may override it.
        'moe_mix_amplitude': True,
        # True : one random training image per band (band i <-> donor band i).
        # False: one random training image per sample, reused for every band.
        'moe_multi_partner_image': False,

        'model_dir': weight_dir,
    }


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()


@contextlib.contextmanager
def _tee_stdout(path):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'a', encoding='utf-8') as f:
        old_stdout = sys.stdout
        sys.stdout = _Tee(old_stdout, f)
        try:
            yield
        finally:
            sys.stdout = old_stdout


def _remove_previous_weights(weight_dir, prefix, keep=None):
    """Delete older checkpoints for one case/seed prefix, sparing one file."""
    keep_abs = os.path.abspath(keep) if keep else None
    pattern = os.path.join(weight_dir, f'{prefix}_*.pth')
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


def _selected_cases(cases):
    raw = os.environ.get('SAM_NOVEL3_CASES')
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
    set_seed(seed)
    cfg['model_dir'] = base_cfg['model_dir']
    # One checkpoint per case/seed (3 seeds per config), overwritten across all
    # source domains on each seed file to save memory.
    cfg['prefix'] = f'sam_novel3_{tag}_seed{seed}'
    best_path = os.path.join(cfg['model_dir'], f'{cfg["prefix"]}_best.pth')

    print(f'\n{"=" * 70}')
    print(f'CASE {case_idx:03d}/{n_cases:03d} [{combo}/{source}]: {tag}')
    print(f'  fft_branch={cfg["use_fft_branch"]} fa={cfg["use_fa"]} '
          f'moe={cfg["use_moe"]} two_way={cfg["use_two_way_fusion"]} '
          f'fusion={cfg["fusion_mode"]}')
    print(f'  filter={cfg["moe_filter_type"]}/{cfg["moe_filter_mode"]} '
          f'bands={cfg["moe_num_bands"]} experts={cfg["moe_num_experts"]} '
          f'k={cfg["moe_top_k"]} '
          f'mix_amplitude={cfg.get("moe_mix_amplitude", True)}')
    print(f'  Source: {source} | Targets: {", ".join(targets)}')
    print(f'  Weight file (per seed, overwritten): {best_path}')
    print(f'{"=" * 70}')
    sys.stdout.flush()

    # Keep the per-seed best checkpoint in place; training overwrites it on
    # the first new best validation loss of this case.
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
        trainable = sum(p.numel() for p in model.parameters()
                        if p.requires_grad)
        print(f'  Params: {params / 1e6:.3f}M '
              f'(trainable: {trainable / 1e6:.3f}M)')
        sys.stdout.flush()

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
            print(f'  WARNING: weight not found at {best_path}; skipping test.')
            return
        load_trainable(model, best_path, device)

        for target in targets:
            result_name = f'sam_novel3_seed{seed}_s_{source}_t_{target}_{tag}'
            metrics = test_sam_novel3_on_target(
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
        _remove_previous_weights(cfg['model_dir'], cfg['prefix'], keep=best_path)


def run_study(study, cases, seed, results_file, weight_dir):
    cfg = get_base_config(seed, weight_dir)
    if os.environ.get('SAM_NOVEL3_EPOCHS'):
        cfg['n_epochs'] = int(os.environ['SAM_NOVEL3_EPOCHS'])
    if os.environ.get('SAM_NOVEL3_PATIENCE'):
        cfg['patience'] = int(os.environ['SAM_NOVEL3_PATIENCE'])

    os.makedirs(weight_dir, exist_ok=True)
    os.makedirs(os.path.dirname(results_file) or '.', exist_ok=True)

    cases = _selected_cases(cases)
    combos = _selected_combos()
    selected_sources = _selected_sources()
    # Fresh per-seed results unless resuming.
    resume = os.environ.get('SAM_NOVEL3_RESUME', '0') == '1'
    if not resume:
        _remove_file(results_file)

    device = torch.device(cfg['device'])
    runner = SequentialDomainRunner(device=device)

    print(f'\n{"#" * 70}')
    print(f'# SAM-novel3 {study.upper()} STUDY')
    print(f'# cases     : {len(cases)}')
    print(f'# combos    : {combos}')
    print(f'# seed      : {seed}')
    print(f'# epochs    : {cfg["n_epochs"]}')
    print(f'# patience  : {cfg["patience"]}')
    print(f'# results   : {results_file}')
    print(f'# weight dir: {weight_dir} (one file per case/seed, overwritten)')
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
    print(f'SAM-novel3 {study.upper()} COMPLETE')
    print(f'Results: {results_file}')
    print(f'{"=" * 70}')
    sys.stdout.flush()
