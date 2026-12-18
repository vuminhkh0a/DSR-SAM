import os
import json
import math
import argparse
import cv2
import numpy as np
from utils.data_io import load_mask

KHOAVM = '/mnt/nvme0/home/utbt/KhoaVM'
NEW_DATASETS = ('TN3K', 'DDTI', 'TNUI', 'BUSI', 'BrEaST', 'BUS_UCLM')


def extract_boxes_from_mask(mask_path, image_size=256, tightness=0.1,
                            dataset=None):
    """Read a 1-channel ground-truth mask with utils/data_io.load_mask and extract one
    bounding box [x_low, y_low, x_high, y_high] (SAM order) per connected region.

    Args:
        mask_path (str): full path to the binary mask (values {0, 255} or {0, 1}).
        image_size (int): masks are resized to (image_size, image_size) by load_mask,
                          so the returned coordinates live in that resized space.
        tightness (float): box area is enlarged by tightness * 100 % around the
                           region center (e.g. 0.1 -> 10% larger area). 0 keeps the
                           tight bounding box.
        dataset (str|None): dataset name used to pick its mask threshold
                            (e.g. TN3K -> >127; default None keeps legacy >0).

    Returns:
        list of [x_low, y_low, x_high, y_high] boxes, one per connected region.
    """
    mask = load_mask(mask_path, image_size, dataset=dataset)
    mask = (mask > 0).astype(np.uint8)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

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


def new_dataset_entries(name, image_size=256, tightness=0.1):
    """Build GT box entries for one new dataset from its fixed manifest."""
    manifest_path = os.path.join(KHOAVM, 'splits', f'{name}.json')
    with open(manifest_path, 'r', encoding='utf-8') as f:
        manifest = json.load(f)
    entries = []
    seen = set()
    for split_rows in manifest['split'].values():
        for rec in split_rows:
            image_rel = rec['image']
            mask_rel = rec['mask']
            image_path = (image_rel if os.path.isabs(image_rel)
                          else os.path.join(KHOAVM, image_rel))
            mask_path = (mask_rel if os.path.isabs(mask_rel)
                         else os.path.join(KHOAVM, mask_rel))
            if image_path in seen:
                continue
            seen.add(image_path)
            entries.append({
                'image': image_path,
                'mask': mask_path,
                'boxes': extract_boxes_from_mask(
                    mask_path, image_size, tightness, dataset=name),
            })
    return entries


def main(tightness=0.1, image_size=256,
         output_path=os.path.join('box_coords', 'box_coords.json'),
         new_only=False):
    if new_only:
        if not os.path.isfile(output_path):
            raise FileNotFoundError(
                f'--new-only requires an existing box file: {output_path}')
        with open(output_path, 'r', encoding='utf-8') as f:
            result = json.load(f)
    else:
        result = {}
        _build_old_entries(result, tightness, image_size)

    for name in NEW_DATASETS:
        result[name] = new_dataset_entries(name, image_size, tightness)

    out_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(out_dir, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)

    for name, entries in result.items():
        n_boxes = sum(len(e['boxes']) for e in entries)
        n_empty = sum(1 for e in entries if not e['boxes'])
        print(f"{name}: {len(entries)} masks, {n_boxes} boxes, {n_empty} empty masks")


def _build_old_entries(result, tightness, image_size):
    otu2d_path = '/mnt/nvme0/home/utbt/KhoaVM/OTU-2D-Dataset/OTU_2D/'
    otu2d_json = '/mnt/nvme0/home/utbt/KhoaVM/OTU-2D-Dataset/OTU_2D_850-150-469.json'
    with open(otu2d_json, 'r') as f:
        otu2d_data = json.load(f)
    otu2d_entries = []
    for items in otu2d_data.values():
        for item in items:
            image_path = otu2d_path + str(item['image'])
            mask_path = otu2d_path + str(item['mask'])
            otu2d_entries.append({
                'image': image_path,
                'mask': mask_path,
                'boxes': extract_boxes_from_mask(mask_path, image_size, tightness),
            })
    result['OTU2D'] = otu2d_entries

    usova_root = '/mnt/nvme0/home/utbt/KhoaVM/USOVA3D_Dataset'
    annotator = 'ovary_r2'
    variant = 'binary'
    with open(os.path.join(usova_root, 'split.json'), 'r', encoding='utf-8') as f:
        usova_split = json.load(f)
    usova_entries = []
    for split_name in ['train', 'val', 'test']:
        for data in usova_split['split'][split_name].values():
            images = [os.path.join(usova_root, rel) for rel in data['images']]
            masks = [os.path.join(usova_root, rel) for rel in data['labels'][annotator][variant]]
            for image_path, mask_path in zip(images, masks):
                usova_entries.append({
                    'image': image_path,
                    'mask': mask_path,
                    'boxes': extract_boxes_from_mask(mask_path, image_size, tightness),
                })
    result['USOVA3D'] = usova_entries

    ovatus_json = '/mnt/nvme0/home/utbt/KhoaVM/OvaTUS/annotations_split.json'
    base = '/mnt/nvme0/home/utbt/KhoaVM/'
    with open(ovatus_json, 'r', encoding='utf-8') as f:
        ovatus_data = json.load(f)
    ovatus_entries = []
    for item in ovatus_data:
        image_path = os.path.join(base, item.get('file_path_img', ''))
        mask_path = os.path.join(base, item.get('file_path_ann', ''))
        ovatus_entries.append({
            'image': image_path,
            'mask': mask_path,
            'boxes': extract_boxes_from_mask(mask_path, image_size, tightness),
        })
    result['OVATUS'] = ovatus_entries


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Extract SAM bounding boxes from ground-truth masks')
    parser.add_argument('--tightness', type=float, default=0.1, help='box area enlargement ratio (0.1 = 10% larger area)')
    parser.add_argument('--image_size', type=int, default=256, help='resized mask resolution (coordinates are in this space)')
    parser.add_argument(
        '--output', type=str,
        default=os.path.join('box_coords', 'box_coords.json'),
        help='output json path')
    parser.add_argument(
        '--new-only', action='store_true',
        help='update only the six new dataset keys in an existing output file, '
             'leaving old entries untouched')
    args = parser.parse_args()
    main(tightness=args.tightness, image_size=args.image_size,
         output_path=args.output, new_only=args.new_only)

# Run command (from the y_DG folder):
#   python -m utils.generate_bounding_box
#   python -m utils.generate_bounding_box --tightness 0 --image_size 512
#   python -m utils.generate_bounding_box --tightness 0.2 \
#       --output box_coords/box_coords_loose.json
