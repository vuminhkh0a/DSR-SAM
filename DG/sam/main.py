"""
SAM + LoRA baseline (SAM ViT-B, LoRA on q/v; prompt encoder and mask decoder
are fine-tuned by default).

Single-source DG: trains on ONE source domain, evaluates on the two
held-out target domains (leave-one-out benchmark, 3 sources x 2 targets
= 6 cases). Prompts are ground-truth bounding boxes from
box_coords/box_coords.json (prompt_method='gt', default).
"""
import os
import sys

import torch

from utils.seed import set_seed
from utils.env import get_device
from utils.sequential_training import SequentialDomainRunner, cleanup_resources
from utils.checkpoint import load_trainable
from DG.sam.data import get_sam_loaders
from DG.sam.model import build_sam
from DG.sam.train import train_sam
from DG.sam.test import test_sam_on_target
import utils.metrics as metrics_utils

if os.environ.get('SAM_RESULTS_FILE'):
    metrics_utils.RESULT_FILE = os.environ['SAM_RESULTS_FILE']
if os.environ.get('SAM_RESULT_SUFFIX'):
    metrics_utils.RESULT_SUFFIX = os.environ['SAM_RESULT_SUFFIX']

set_seed()

DATASETS = ['OTU', 'OVATUS', 'USOVA']


def run_single_source(source, targets, cfg, runner):
    cfg = dict(cfg)
    set_seed(cfg.get('seed', 42))
    cfg['model_dir'] = os.environ.get('SAM_WEIGHT_DIR', 'weights/sam_lora/')
    cfg['prefix'] = f'{cfg["model_type"]}_sam_seed{cfg.get("seed", 42)}'
    if os.environ.get('SAM_SMOKE') == '1':
        cfg['prefix'] += '_smoke'

    print(f'\n{"="*70}')
    print('TRAINING')
    print(f'Backbone: {cfg["model_type"]} + LoRA (rank {cfg["rank"]})')
    print(f'Source: {source}')
    print(f'Targets: {", ".join(targets)}')
    print(f'{"="*70}')
    sys.stdout.flush()

    with runner.domain_context():
        device = cfg['device']

        model = build_sam(
            checkpoint=cfg['checkpoint'], model_type=cfg['model_type'],
            image_size=cfg['image_size'], rank=cfg['rank']).to(device)

        params = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f'\nModel params: {params/1e6:.3f}M (trainable: {trainable/1e6:.3f}M)')
        sys.stdout.flush()

        if cfg['phase'] == 'train':
            train_loader, val_loader = get_sam_loaders(
                source, image_size=cfg['image_size'],
                batch_size=cfg['batch_size'], num_workers=cfg['num_workers'],
                pin_memory=cfg['pin_memory'],
                prompt_method=cfg['prompt_method'],
                yolo_size=cfg['prompt_yolo_size'],
            )
            runner.register_loaders(train_loader)
            runner.register_loaders(val_loader)

            train_sam(model, train_loader, val_loader, device, cfg)
            runner.destroy_loaders()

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
                print(f'Target: {target}')
                print(f'Weight: {weight_tag}')
                test_sam_on_target(
                    model, target, device,
                    image_size=cfg['image_size'], batch_size=cfg['batch_size'],
                    num_workers=cfg['num_workers'], pin_memory=cfg['pin_memory'],
                    source_name=source, model_type=cfg['model_type'],
                    write_results=cfg['write_results'], weight_tag=weight_tag,
                    prompt_method=cfg['prompt_method'],
                    yolo_size=cfg['prompt_yolo_size'],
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
    'device': get_device(),
    'seed': int(os.environ.get('SEED', 42)),

    'n_epochs': 100,
    'base_lr': 0.0005,
    'patience': 20,
    'num_classes': 1,
    'rank': 8,

    'save_last_epoch': False,
    'write_results': True,
    'phase': 'train',

    'model_type': 'vit_b',
    'checkpoint': 'weights/sam/sam_vit_b_01ec64.pth',
    'prompt_method': os.environ.get('PROMPT_METHOD', 'gt'),
    'prompt_yolo_size': os.environ.get('PROMPT_YOLO_SIZE', 'm'),
}

SINGLE_SOURCE_RUNS = [
    ('OTU', ['OVATUS', 'USOVA']),
    ('OVATUS', ['OTU', 'USOVA']),
    ('USOVA', ['OTU', 'OVATUS']),
]


if __name__ == '__main__':
    smoke = os.environ.get('SAM_SMOKE') == '1'
    if smoke:
        runs = [('OTU', ['OVATUS'])]
        CONFIG['n_epochs'] = 1
        CONFIG['write_results'] = False
    else:
        runs = SINGLE_SOURCE_RUNS
        if os.environ.get('SAM_DOMAINS'):
            runs = [(s, [t for t in ts if t in DATASETS])
                    for s, ts in SINGLE_SOURCE_RUNS
                    if s in os.environ['SAM_DOMAINS'].split(',')]
        if os.environ.get('SAM_EPOCHS'):
            CONFIG['n_epochs'] = int(os.environ['SAM_EPOCHS'])

    device = torch.device(CONFIG['device'])
    runner = SequentialDomainRunner(device=device)

    for source, targets in runs:
        cleanup_resources(device)
        run_single_source(source, targets, CONFIG, runner)
