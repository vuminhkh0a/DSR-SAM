"""
UltraSAM data loading: test-only box-prompt evaluation.

Images/masks are read at 256 with utils.data_io (same as every other DG
method); USOVA blank-GT slices are already filtered by
utils.data.get_datasets. Boxes come from y_DG/box_coords.json (256-space)
and are scaled to the native 1024 resolution in test.py.
"""
import torch
from torch.utils.data import Dataset

from utils.data import _make_loader, get_paths
from utils.data_io import read_image_mask
from utils.prompts import all_boxes_for_images, collate_prompt_batch

class UltraSAMBoxDataset(Dataset):
    """Returns (image [3,H,W], mask [1,H,W], bbox [N,4]) per slice; missing
    boxes fall back to the full image."""

    def __init__(self, images, masks, image_size=256, boxes=None, name=None):
        self.images = images
        self.masks = masks
        self.image_size = image_size
        self.name = name
        if boxes is None:
            boxes = [[[0, 0, image_size, image_size]] for _ in images]
        self.boxes = [[list(b) for b in bs] for bs in boxes]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        image, mask = read_image_mask(self.images[i], self.masks[i],
                                      self.image_size, dataset=self.name)
        bbox = torch.as_tensor(self.boxes[i], dtype=torch.float32)
        return image, mask, bbox


def _collect_split(name, image_size, split):
    return get_paths(name, split)


def get_ultrasam_target_loader(target_name, image_size, batch_size,
                             num_workers, pin_memory, split='test'):
    """Target loader with standard box prompts (split='test')."""
    imgs, masks = _collect_split(target_name, image_size, split)
    boxes = all_boxes_for_images(imgs, image_size=image_size)
    dataset = UltraSAMBoxDataset(imgs, masks, image_size=image_size, boxes=boxes,
                                 name=target_name)
    return _make_loader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=pin_memory,
                        collate_fn=collate_prompt_batch)
