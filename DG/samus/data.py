"""
SAMUS data loading: single-source leave-one-out benchmark.

Images/masks are read with utils.data_io (same as every other DG method);
USOVA blank-GT slices are already filtered by utils.data.get_datasets.

Prompts are ground-truth bounding boxes from ``box_coords/box_coords.json``.
Boxes are 256-space, matching ``image_size``.

No data augmentation is used: the prompt is a fixed GT box, so geometric
augmentation would rotate/scale the image but not the box.
"""
import torch
from torch.utils.data import Dataset

from utils.data import _make_loader, get_paths
from utils.data_io import read_image_mask
from utils.prompts import all_boxes_for_images, collate_prompt_batch


class SamusDataset(Dataset):
    """Single-source dataset with GT box prompts.

    Returns (image [3,H,W], mask [1,H,W], bbox [1,4]) per slice.
    """

    def __init__(self, images, masks, boxes, image_size=256, name=None):
        self.images = images
        self.masks = masks
        self.boxes = boxes
        self.image_size = image_size
        self.name = name

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        image, mask = read_image_mask(self.images[i], self.masks[i],
                                      self.image_size, dataset=self.name)
        bbox = torch.as_tensor(self.boxes[i], dtype=torch.float32)
        return image, mask, bbox


def _collect_split(name, image_size, split):
    images, masks = get_paths(name, split)
    boxes = all_boxes_for_images(images, image_size=image_size)
    return images, masks, boxes


def get_samus_loaders(source_name, image_size, batch_size, num_workers,
                      pin_memory):
    """Train/val loaders for one source domain."""
    train_imgs, train_masks, train_boxes = _collect_split(
        source_name, image_size, 'train')
    print(f'Dataset: {source_name} | Source train: {len(train_imgs)}')
    val_imgs, val_masks, val_boxes = _collect_split(
        source_name, image_size, 'val')
    print(f'Dataset: {source_name} | Source val: {len(val_imgs)}')

    train_dataset = SamusDataset(train_imgs, train_masks, train_boxes,
                                 image_size=image_size, name=source_name)
    val_dataset = SamusDataset(val_imgs, val_masks, val_boxes,
                               image_size=image_size, name=source_name)
    train_loader = _make_loader(train_dataset, batch_size, shuffle=True,
                                num_workers=num_workers, pin_memory=pin_memory,
                                drop_last=True,
                                collate_fn=collate_prompt_batch)
    val_loader = _make_loader(val_dataset, batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=pin_memory,
                              collate_fn=collate_prompt_batch)
    return train_loader, val_loader


def get_samus_target_loader(target_name, image_size, batch_size, num_workers,
                            pin_memory, split='test'):
    """Target loader with GT box prompts (split='test')."""
    imgs, masks, boxes = _collect_split(target_name, image_size, split)
    dataset = SamusDataset(imgs, masks, boxes, image_size=image_size,
                           name=target_name)
    return _make_loader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=pin_memory,
                        collate_fn=collate_prompt_batch)
