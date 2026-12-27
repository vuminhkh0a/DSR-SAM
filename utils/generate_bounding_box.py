"""Generate SAM-style bounding-box prompts for every dataset from GT masks.

Output format::

    {
      "OTU2D": [{"image": ..., "mask": ..., "boxes": [[x0, y0, x1, y1], ...]}, ...],
      "USOVA3D": [...],
      ...
    }

* Coordinates live in the resized ``image_size x image_size`` mask space
  (256 by default), in ``[x_low, y_low, x_high, y_high]`` order.
* One box is produced per 8-connected GT foreground region; blank masks get
  ``"boxes": []``.
* ``tightness=0.1`` enlarges box area by 10% around its centre
  (linear scale ``sqrt(1 + tightness)``).
"""
import argparse
import json
import math
import os

import cv2

from utils.data import get_paths
from utils.data_io import load_mask

SPLITS = ('train', 'val', 'test')

# Output key -> dataset name accepted by utils.data.get_paths.
BOX_KEY_DATASETS = (
    ('OTU2D', 'OTU'),
    ('USOVA3D', 'USOVA'),
    ('OVATUS', 'OVATUS'),
    ('BUS_UC', 'BUS_UC'),
    ('BUSBRA', 'BUSBRA'),
    ('BUSI_WHU', 'BUSI_WHU'),
    ('TN3K', 'TN3K'),
    ('DDTI', 'DDTI'),
    ('TNUI', 'TNUI'),
    ('BUSI', 'BUSI'),
    ('BrEaST', 'BrEaST'),
    ('BUS_UCLM', 'BUS_UCLM'),
)


def extract_boxes_from_mask(mask_path, image_size=256, tightness=0.1,
                            dataset=None):
    """Return one ``[x_low, y_low, x_high, y_high]`` box per 8-connected
    foreground region of the GT mask."""
    mask = load_mask(mask_path, image_size, dataset=dataset)
    mask = (mask > 0).astype('uint8')

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8)

    scale = math.sqrt(1.0 + max(tightness, 0.0))
    boxes = []
    for i in range(1, num_labels):
        x_low = int(stats[i, cv2.CC_STAT_LEFT])
        y_low = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        x_high = x_low + w
        y_high = y_low + h

        if tightness > 0:
            cx = x_low + w / 2.0
            cy = y_low + h / 2.0
            nw = w * scale
            nh = h * scale
            x_low = int(round(cx - nw / 2.0))
            y_low = int(round(cy - nh / 2.0))
            x_high = int(round(cx + nw / 2.0))
            y_high = int(round(cy + nh / 2.0))

        x_low = max(0, min(x_low, image_size))
        y_low = max(0, min(y_low, image_size))
        x_high = max(0, min(x_high, image_size))
        y_high = max(0, min(y_high, image_size))
        boxes.append([x_low, y_low, x_high, y_high])

    return boxes


def build_dataset_entries(dataset, image_size=256, tightness=0.1):
    """Build all GT box entries for every split of one dataset."""
    entries = []
    for split in SPLITS:
        images, masks = get_paths(dataset, split, filter_blank_gt=False)
        for image_path, mask_path in zip(images, masks):
            entries.append({
                'image': image_path,
                'mask': mask_path,
                'boxes': extract_boxes_from_mask(
                    mask_path, image_size, tightness, dataset=dataset),
            })
    return entries


def build_all_entries(image_size=256, tightness=0.1):
    """Build ``{box_key: entries}`` for every supported dataset."""
    return {
        box_key: build_dataset_entries(dataset, image_size, tightness)
        for box_key, dataset in BOX_KEY_DATASETS
    }


def write_box_coords(result, output_path):
    out_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(out_dir, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)


def main(tightness=0.1, image_size=256,
         output_path=os.path.join('box_coords', 'box_coords2.json')):
    result = build_all_entries(image_size=image_size, tightness=tightness)
    write_box_coords(result, output_path)

    print(f'wrote {output_path}')
    for box_key, entries in result.items():
        n_boxes = sum(len(e['boxes']) for e in entries)
        n_empty = sum(1 for e in entries if not e['boxes'])
        print(f'{box_key}: {len(entries)} masks, {n_boxes} boxes, '
              f'{n_empty} empty masks')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Extract SAM bounding boxes from ground-truth masks')
    parser.add_argument('--tightness', type=float, default=0.1,
                        help='box area enlargement ratio (0.1 = 10% larger area)')
    parser.add_argument('--image_size', type=int, default=256,
                        help='resized mask resolution (coordinates are in this space)')
    parser.add_argument(
        '--output', type=str,
        default=os.path.join('box_coords', 'box_coords2.json'),
        help='output json path')
    args = parser.parse_args()
    main(tightness=args.tightness, image_size=args.image_size,
         output_path=args.output)
