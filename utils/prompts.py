"""Shared bounding-box prompt loading for every DG method.

Boxes are ground-truth boxes from ``box_coords/box_coords.json`` (read-only).

``all_boxes_for_images`` returns every box stored for an image (one box per
connected GT region from ``utils.generate_bounding_box``) so multi-box
datasets are not truncated to the first box.  Missing/empty boxes fall back to
the full image.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BOX_COORDS_DIR = PROJECT_ROOT / 'box_coords'
BOX_COORDS_PATH = BOX_COORDS_DIR / 'box_coords.json'


def _norm_path(path):
    return os.path.normpath(os.path.abspath(str(path)))


def _load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_entries(path=None):
    """Return one flat list of ``{image, mask, boxes}`` entries."""
    resolved = str(path) if path else str(BOX_COORDS_PATH)
    if not os.path.isfile(resolved):
        raise FileNotFoundError(f'Ground-truth prompt file not found: {resolved}')
    data = _load_json(resolved)
    entries = []
    for value in data.values():
        entries.extend(value)
    return entries


@lru_cache(maxsize=32)
def _cached_all_box_map(path):
    entries = load_entries(path=path)
    box_map = {}
    for e in entries:
        boxes = e.get('boxes') or []
        box_map[_norm_path(e['image'])] = [list(b) for b in boxes]
    return box_map


def load_all_box_map(path=None):
    """Map normalized image path -> list of all boxes for that image."""
    return _cached_all_box_map(None if path is None else str(path))


def all_boxes_for_images(images, image_size=256, path=None):
    """Return ``list[list[box]]`` with every box per image.

    Images with no boxes fall back to one full-image box so callers always
    have at least one valid prompt.
    """
    box_map = load_all_box_map(path=path)
    fallback = [0, 0, int(image_size), int(image_size)]
    all_boxes = []
    for img in images:
        boxes = box_map.get(_norm_path(img))
        if not boxes:
            boxes = [fallback]
        all_boxes.append([list(b) for b in boxes])
    return all_boxes


def collate_prompt_batch(batch):
    """Collate ``(image, mask, bbox[N_i,4])`` items with box padding.

    Padded box slots are filled with ``[-1, -1, -1, -1]`` so model forward
    code can ignore them via validity checks (``x2 > x1 and y2 > y1``).
    """
    images = torch.stack([item[0] for item in batch], dim=0)
    masks = torch.stack([item[1] for item in batch], dim=0)
    boxes = []
    for item in batch:
        bbox = item[2]
        if not torch.is_tensor(bbox):
            bbox = torch.as_tensor(bbox, dtype=torch.float32)
        bbox = bbox.float()
        if bbox.dim() == 1:
            bbox = bbox.unsqueeze(0)
        boxes.append(bbox)
    max_n = max(b.shape[0] for b in boxes)
    padded = boxes[0].new_full((len(boxes), max_n, 4), -1.0)
    for i, bbox in enumerate(boxes):
        padded[i, :bbox.shape[0], :] = bbox
    return images, masks, padded
