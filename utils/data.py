import json
import os

import cv2
import torch
from torch.utils.data import DataLoader, Dataset

from utils.data_io import read_image_mask
from utils.seed import *

set_seed()
# Kept for backward compatibility (e.g. ``DG.dualnormalization.main`` imports
# it). ``_make_loader`` no longer uses this shared global: it now creates a
# fresh generator per loader so DataLoader shuffling is scoped to the current
# run seed instead of the whole process history.
generator = get_generator()


class _SimpleDataLoader(DataLoader):
    """Minimal PyTorch DataLoader wrapper with the standard seed/worker knobs."""

    def __init__(self, dataset, batch_size=1, shuffle=False, num_workers=0,
                 pin_memory=False, drop_last=False, collate_fn=None,
                 generator=None, worker_init_fn=None):
        super().__init__(
            dataset, batch_size=batch_size, shuffle=shuffle,
            num_workers=num_workers, pin_memory=pin_memory,
            drop_last=drop_last, collate_fn=collate_fn,
            generator=generator, worker_init_fn=worker_init_fn,
        )


def _make_loader(dataset, batch_size, shuffle, num_workers, pin_memory,
                 drop_last=False, collate_fn=None):
    return _SimpleDataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=pin_memory,
        drop_last=drop_last, collate_fn=collate_fn,
        generator=get_generator(), worker_init_fn=worker_init_fn,
    )


class Custom_Dataset(Dataset):
    def __init__(self, images, masks, transform=None, name=None, image_size=None,
                 labels=None):
        self.images = images
        self.masks = masks
        self.name = name
        self.transform = transform
        self.image_size = image_size
        # Optional benign/malignant label per sample (breast-US datasets only).
        self.labels = labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        if self.transform is None:
            return read_image_mask(self.images[i], self.masks[i],
                                   self.image_size, dataset=self.name)
        image, mask = read_image_mask(self.images[i], self.masks[i],
                                      self.image_size, dataset=self.name)
        image = image.permute(1, 2, 0).numpy()
        mask = mask.permute(1, 2, 0).numpy()
        aug = self.transform(image=image, mask=mask)
        image = aug['image']
        mask = torch.tensor(aug['mask']).permute(2, 0, 1)
        return image.float(), mask.float()


def _is_blank_mask(mask_path):
    """True if GT mask is completely blank (all zeros), like z_SSL."""
    m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        return True  # unreadable -> treat as blank / skip
    return (m > 0).sum() == 0


def _filter_blank_pairs(imgs, masks):
    kept_imgs, kept_masks, n_skipped = [], [], 0
    for img_p, mask_p in zip(imgs, masks):
        if _is_blank_mask(mask_p):
            n_skipped += 1
            continue
        kept_imgs.append(img_p)
        kept_masks.append(mask_p)
    return kept_imgs, kept_masks, n_skipped


_NEW_DATASET_NAMES = ('TN3K', 'DDTI', 'TNUI', 'BUSI', 'BrEaST', 'BUS_UCLM')


def get_paths(dataset, split, filter_blank_gt=True):
    """Return ``(image_paths, mask_paths)`` for one dataset split."""
    if split not in ('train', 'val', 'test'):
        raise ValueError(f"split must be 'train', 'val' or 'test', got {split!r}")

    images, masks = [], []

    if dataset == 'OTU':
        OTU_PATH = '/mnt/nvme0/home/utbt/KhoaVM/OTU-2D-Dataset/OTU_2D/'
        with open('/mnt/nvme0/home/utbt/KhoaVM/OTU-2D-Dataset/OTU_2D_850-150-469.json', 'r') as f:
            data = json.load(f)
        for item in data:
            if item != split:
                continue
            for i in range(len(data[item])):
                images.append(OTU_PATH + str(data[item][i]['image']))
                masks.append(OTU_PATH + str(data[item][i]['mask']))

    elif dataset == 'USOVA':
        ANNOTATOR = "ovary_r2"
        VARIANT   = "binary"
        DATASET_ROOT = "/mnt/nvme0/home/utbt/KhoaVM/USOVA3D_Dataset"
        s = '/mnt/nvme0/home/utbt/KhoaVM/USOVA3D_Dataset/split.json'
        with open(s, encoding="utf-8") as f:
            split_data = json.load(f)

        for _, data in split_data["split"][split].items():
            for img_rel in data["images"]:
                images.append(os.path.join(DATASET_ROOT, img_rel))
            for mask_rel in data["labels"][ANNOTATOR][VARIANT]:
                masks.append(os.path.join(DATASET_ROOT, mask_rel))

        if filter_blank_gt:
            images, masks, n_skipped = _filter_blank_pairs(images, masks)
            print(f"Dataset: {dataset} | split={split} | skipped blank-GT samples "
                  f"({n_skipped})")

    elif dataset == 'OVATUS':
        JSON_PATH = '/mnt/nvme0/home/utbt/KhoaVM/OvaTUS/annotations_split.json'
        BASE = '/mnt/nvme0/home/utbt/KhoaVM/'
        with open(JSON_PATH, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for item in data:
            if item.get('split', '').lower() != split:
                continue
            images.append(os.path.join(BASE, item.get('file_path_img', '')))
            masks.append(os.path.join(BASE, item.get('file_path_ann', '')))

    elif dataset in ('BUS_UC', 'BUSBRA', 'BUSI_WHU'):
        KHOAVM = '/mnt/nvme0/home/utbt/KhoaVM'
        with open(os.path.join(KHOAVM, 'splits', f'{dataset}.json'), 'r',
                  encoding='utf-8') as f:
            manifest = json.load(f)['split']
        for rec in manifest[split]:
            images.append(os.path.join(KHOAVM, rec['image']))
            masks.append(os.path.join(KHOAVM, rec['mask']))

        if filter_blank_gt:
            images, masks, n_skipped = _filter_blank_pairs(images, masks)
            if n_skipped:
                print(f"Dataset: {dataset} | split={split} | skipped blank-GT "
                      f"samples ({n_skipped})")

    elif dataset in _NEW_DATASET_NAMES:
        KHOAVM = '/mnt/nvme0/home/utbt/KhoaVM'
        with open(os.path.join(KHOAVM, 'splits', f'{dataset}.json'), 'r',
                  encoding='utf-8') as f:
            manifest = json.load(f)
        for rec in manifest['split'][split]:
            images.append(os.path.join(KHOAVM, rec['image']))
            masks.append(os.path.join(KHOAVM, rec['mask']))

        if filter_blank_gt:
            images, masks, n_skipped = _filter_blank_pairs(images, masks)
            if n_skipped:
                print(f"Dataset: {dataset} | split={split} | skipped blank-GT "
                      f"samples ({n_skipped})")

    return images, masks


def get_datasets(dataset, split, image_size, transform=None,
                 filter_blank_gt=True):
    """Return one ``Custom_Dataset`` for ``dataset`` and ``split``."""
    images, masks = get_paths(dataset, split,
                              filter_blank_gt=filter_blank_gt)
    return Custom_Dataset(images=images, masks=masks, name=dataset,
                          image_size=image_size, transform=transform)


def get_loaders(dataset, split, image_size, batch_size, num_workers,
                pin_memory, transform=None, shuffle=False, drop_last=False,
                filter_blank_gt=True):
    """Return one DataLoader for ``dataset`` and ``split``."""
    dataset_obj = get_datasets(dataset, split, image_size=image_size,
                               transform=transform,
                               filter_blank_gt=filter_blank_gt)
    return _make_loader(
        dataset_obj, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=pin_memory,
        drop_last=drop_last,
    )
