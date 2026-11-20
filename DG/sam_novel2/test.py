"""
SAM-novel2 testing: evaluate one target domain with bounding-box prompts.

``target_name == source_name`` is the in-domain run; the other targets are
out-of-domain.  Metrics follow the other DG methods.  Results can be written
with exact run names (no ``gpuN_`` prefix) via ``save_results_exact``.
"""
import json
import os

import numpy as np
import torch

from DG.sam_novel2.data import get_sam_novel2_target_loader
from utils.metrics import metric_dice_iou_prec_rec_hd95


def save_results_exact(name, results_dict, file_path):
    """Insert/update one result row without the repo's ``gpuN_`` prefix."""
    keys = ('dice', 'iou', 'precision', 'recall', 'hd95')
    ordered = {k: float(results_dict[k]) for k in keys}
    existing = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            existing = json.load(f)
            if isinstance(existing, dict):
                existing = [existing]
    except (FileNotFoundError, json.JSONDecodeError):
        existing = []

    entry = {'name': str(name), 'results': ordered}
    updated = []
    inserted = False
    for old in existing:
        if isinstance(old, dict) and old.get('name') == entry['name']:
            if not inserted:
                updated.append(entry)
                inserted = True
            continue
        updated.append(old)
    if not inserted:
        updated.append(entry)

    os.makedirs(os.path.dirname(file_path) or '.', exist_ok=True)
    with open(file_path, 'w', encoding='utf-8') as f:
        if not updated:
            f.write('[]\n')
            return
        f.write('[\n')
        for i, row in enumerate(updated):
            comma = ',' if i < len(updated) - 1 else ''
            f.write('  {"name": ' + json.dumps(row['name']) + ',\n')
            f.write('   "results": ' + json.dumps(row['results']) + '}' + comma + '\n')
        f.write(']\n')


@torch.no_grad()
def test_sam_novel2_on_target(model, target_name, device, image_size, batch_size,
                              num_workers, pin_memory, source_name,
                              model_type='vit_b', write_results=False,
                              weight_tag='best', prompt_method='gt',
                              yolo_size='m', model_tag='sam_novel2',
                              results_file=None, result_name=None):
    model.eval()
    loader = get_sam_novel2_target_loader(
        target_name, image_size, batch_size, num_workers, pin_memory,
        split='test', prompt_method=prompt_method, yolo_size=yolo_size,
        source_name=source_name)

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

        results = metric_dice_iou_prec_rec_hd95(
            y_pred=probs, y_true=masks, with_hd95=True, threshold=0.5)
        running_dice += results['dice']
        running_iou += results['iou']
        running_precision += results['precision']
        running_recall += results['recall']
        running_hd95 += results['hd95']

    n = len(loader)
    avg_dice = running_dice / n * 100
    avg_iou = running_iou / n * 100
    avg_precision = running_precision / n * 100
    avg_recall = running_recall / n * 100
    avg_hd95 = running_hd95 / n

    if result_name is None:
        result_name = (f'{model_type}_{model_tag}_s_{source_name}'
                       f'_t_{target_name}_{weight_tag}')

    print(f'[weight: {weight_tag}] Target {target_name} | Dice: {avg_dice:.2f} | '
          f'IoU: {avg_iou:.2f} | Prec: {avg_precision:.2f} | '
          f'Rec: {avg_recall:.2f} | HD95: {avg_hd95:.2f}')

    if write_results:
        if results_file is None:
            results_file = 'results.json'
        save_results_exact(result_name, {
            'dice': np.round(avg_dice, 2),
            'iou': np.round(avg_iou, 2),
            'precision': np.round(avg_precision, 2),
            'recall': np.round(avg_recall, 2),
            'hd95': np.round(avg_hd95, 2),
        }, results_file)

    return avg_dice, avg_iou, avg_precision, avg_recall, avg_hd95
