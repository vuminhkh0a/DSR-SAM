"""
SAM-novel2 data loading: single-source benchmark.

Trains on one source domain and evaluates on the source test split first,
then the other domains of the same dataset combo.  Ovarian and breast
combos are never mixed.  Bounding-box prompts come from
``box_coords/box_coords.json`` by default (``prompt_method='gt'``) or from
``box_coords/box_coords_yolov8_<size>.json`` (``prompt_method='yolov8'``).
No data augmentation is used.
"""
import torch
from torch.utils.data import Dataset

from utils.data import _make_loader, get_datasets
from utils.data_io import read_image_mask
from utils.prompts import all_boxes_for_images, collate_prompt_batch


DATASET_COMBOS = {
    'ovarian': ('OTU', 'OVATUS', 'USOVA'),
    'breast': ('BUS_UC', 'BUSBRA', 'BUSI_WHU', 'BUSI', 'BrEaST', 'BUS_UCLM'),
    'thyroid': ('TN3K', 'DDTI', 'TNUI'),
}
DEFAULT_COMBOS = ('ovarian', 'breast', 'thyroid')


def combo_runs(combo):
    """Return ``[(source, [source, other1, other2]), ...]`` for one combo."""
    datasets = DATASET_COMBOS[combo]
    return [(source, [source] + [d for d in datasets if d != source])
            for source in datasets]


class SamNovel2Dataset(Dataset):
    """Single-source dataset with box prompts.

    Returns ``(image [3,H,W], mask [1,H,W], bbox [N,4])`` per slice, where
    N is the number of GT boxes for that image.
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
        image, mask = read_image_mask(
            self.images[i], self.masks[i], self.image_size,
            dataset=self.name)
        bbox = torch.as_tensor(self.boxes[i], dtype=torch.float32)
        return image, mask, bbox


def _collect_split(name, image_size, split, prompt_method='gt', yolo_size='m',
                   source_name=None):
    train_ds, valid_ds, test_ds = get_datasets(
        name=name, image_size=image_size, transform=None)
    ds = {'train': train_ds, 'val': valid_ds, 'test': test_ds}[split]
    boxes = all_boxes_for_images(
        ds.images, prompt_method=prompt_method, yolo_size=yolo_size,
        source=source_name if source_name is not None else name,
        target=name, image_size=image_size,
    )
    return ds.images, ds.masks, boxes


def get_sam_novel2_loaders(source_name, image_size, batch_size, num_workers,
                           pin_memory, prompt_method='gt', yolo_size='m'):
    """Train/val loaders for one source domain."""
    train_imgs, train_masks, train_boxes = _collect_split(
        source_name, image_size, 'train', prompt_method, yolo_size,
        source_name)
    print(f'Dataset: {source_name} | Source train: {len(train_imgs)}')
    val_imgs, val_masks, val_boxes = _collect_split(
        source_name, image_size, 'val', prompt_method, yolo_size, source_name)
    print(f'Dataset: {source_name} | Source val: {len(val_imgs)}')

    train_dataset = SamNovel2Dataset(
        train_imgs, train_masks, train_boxes, image_size=image_size,
        name=source_name)
    val_dataset = SamNovel2Dataset(
        val_imgs, val_masks, val_boxes, image_size=image_size,
        name=source_name)

    train_loader = _make_loader(train_dataset, batch_size, shuffle=True,
                                num_workers=num_workers, pin_memory=pin_memory,
                                drop_last=True,
                                collate_fn=collate_prompt_batch)
    val_loader = _make_loader(val_dataset, batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=pin_memory,
                              collate_fn=collate_prompt_batch)
    return train_loader, val_loader


def get_sam_novel2_target_loader(target_name, image_size, batch_size,
                                 num_workers, pin_memory, split='test',
                                 prompt_method='gt', yolo_size='m',
                                 source_name=None):
    """Target loader with box prompts (split='test' by default)."""
    imgs, masks, boxes = _collect_split(
        target_name, image_size, split, prompt_method, yolo_size, source_name)
    dataset = SamNovel2Dataset(imgs, masks, boxes, image_size=image_size,
                               name=target_name)
    loader = _make_loader(dataset, batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=pin_memory,
                          collate_fn=collate_prompt_batch)
    return loader
