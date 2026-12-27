"""
BUSSAM data loading: single-source leave-one-out benchmark.

Images/masks are read with utils.data_io (same as every other DG method);
USOVA blank-GT slices are already filtered by utils.data.get_datasets.

Prompts are ground-truth bounding boxes from ``box_coords/box_coords.json``.
Boxes are 256-space, matching ``image_size``.

Training keeps only the repo's photometric augmentation (gamma + contrast).
The repo's geometric ops (rotation, scale/crop) are omitted: the prompt is a
fixed GT box, so moving the image would misalign it.
"""
import numpy as np
import torch
import torchvision.transforms.functional as TF
from torchvision import transforms
from torch.utils.data import Dataset

from utils.data import _make_loader, get_paths
from utils.data_io import read_image_mask
from utils.prompts import all_boxes_for_images, collate_prompt_batch


def _bussam_augment(image, mask):
    """Repo photometric augmentation (gamma + contrast) on [3,H,W] tensors."""
    if np.random.rand() < 0.5:                       # gamma enhancement
        g = np.random.randint(10, 25) / 10.0
        image = image ** (1.0 / g)
    image_p = TF.to_pil_image(image)
    if np.random.rand() < 0.5:                       # random contrast
        image_p = transforms.ColorJitter(contrast=(0.8, 2.0))(image_p)
    return TF.to_tensor(image_p), mask


class BussamDataset(Dataset):
    """Single-source dataset with GT box prompts.

    Returns (image [3,H,W], mask [1,H,W], bbox [1,4]) per slice.
    """

    def __init__(self, images, masks, boxes, image_size=256, augment=False,
                 name=None):
        self.images = images
        self.masks = masks
        self.boxes = boxes
        self.image_size = image_size
        self.augment = augment
        self.name = name

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        image, mask = read_image_mask(self.images[i], self.masks[i],
                                      self.image_size, dataset=self.name)
        if self.augment:
            image, mask = _bussam_augment(image, mask)
        bbox = torch.as_tensor(self.boxes[i], dtype=torch.float32)
        return image, mask, bbox


def _collect_split(name, image_size, split):
    images, masks = get_paths(name, split)
    boxes = all_boxes_for_images(images, image_size=image_size)
    return images, masks, boxes


def get_bussam_loaders(source_name, image_size, batch_size, num_workers,
                       pin_memory):
    """Train/val loaders for one source domain."""
    train_imgs, train_masks, train_boxes = _collect_split(
        source_name, image_size, 'train')
    print(f'Dataset: {source_name} | Source train: {len(train_imgs)}')
    val_imgs, val_masks, val_boxes = _collect_split(
        source_name, image_size, 'val')
    print(f'Dataset: {source_name} | Source val: {len(val_imgs)}')

    train_dataset = BussamDataset(train_imgs, train_masks, train_boxes,
                                  image_size=image_size, augment=True,
                                  name=source_name)
    val_dataset = BussamDataset(val_imgs, val_masks, val_boxes,
                                image_size=image_size, augment=False,
                                name=source_name)
    train_loader = _make_loader(train_dataset, batch_size, shuffle=True,
                                num_workers=num_workers, pin_memory=pin_memory,
                                drop_last=True,
                                collate_fn=collate_prompt_batch)
    val_loader = _make_loader(val_dataset, batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=pin_memory,
                              collate_fn=collate_prompt_batch)
    return train_loader, val_loader


def get_bussam_target_loader(target_name, image_size, batch_size, num_workers,
                             pin_memory, split='test'):
    """Target loader with GT box prompts (split='test')."""
    imgs, masks, boxes = _collect_split(target_name, image_size, split)
    dataset = BussamDataset(imgs, masks, boxes, image_size=image_size,
                            name=target_name)
    return _make_loader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=pin_memory,
                        collate_fn=collate_prompt_batch)
