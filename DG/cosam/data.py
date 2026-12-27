"""
CoSAM data loading: single-source leave-one-out benchmark.

Images/masks are read with utils.data_io (same as every other DG method);
USOVA blank-GT slices are already filtered by utils.data.get_datasets.
No data augmentation is used (benchmark convention; the paper presents no
augmentation component).

CoSAM needs no prompts (coarse masks come from the model itself), so plain
(image, mask) pairs are returned.
"""
from torch.utils.data import Dataset

from utils.data import _make_loader, get_paths
from utils.data_io import read_image_mask


class CosamDataset(Dataset):
    """Single-source dataset, returns (image [3,H,W], mask [1,H,W])."""

    def __init__(self, images, masks, image_size=256, name=None):
        self.images = images
        self.masks = masks
        self.image_size = image_size
        self.name = name

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return read_image_mask(self.images[i], self.masks[i], self.image_size,
                               dataset=self.name)


def _collect_split(name, image_size, split):
    return get_paths(name, split)


def get_cosam_loaders(source_name, image_size, batch_size, num_workers,
                      pin_memory):
    """Train/val loaders for one source domain."""
    train_imgs, train_masks = _collect_split(source_name, image_size, 'train')
    print(f'Dataset: {source_name} | Source train: {len(train_imgs)}')
    val_imgs, val_masks = _collect_split(source_name, image_size, 'val')
    print(f'Dataset: {source_name} | Source val: {len(val_imgs)}')

    train_loader = _make_loader(
        CosamDataset(train_imgs, train_masks, image_size=image_size,
                     name=source_name),
        batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=pin_memory, drop_last=True)
    val_loader = _make_loader(
        CosamDataset(val_imgs, val_masks, image_size=image_size,
                     name=source_name),
        batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=pin_memory)
    return train_loader, val_loader


def get_cosam_target_loader(target_name, image_size, batch_size, num_workers,
                            pin_memory, split='test'):
    """Target loader (split='test' by default)."""
    imgs, masks = _collect_split(target_name, image_size, split)
    dataset = CosamDataset(imgs, masks, image_size=image_size,
                           name=target_name)
    return _make_loader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=pin_memory)
