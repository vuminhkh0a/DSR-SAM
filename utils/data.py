import errno
import gc
import numpy as np
import os
import cv2
import json
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from utils.data_io import binarize_mask
from utils.seed import *

set_seed()
# Kept for backward compatibility (e.g. ``DG.dualnormalization.main`` imports
# it). ``_make_loader`` no longer uses this shared global: it now creates a
# fresh generator per loader so DataLoader shuffling is scoped to the current
# run seed instead of the whole process history.
generator = get_generator()


def _is_resource_exhaustion(exc):
    """True for OS thread/process exhaustion raised while starting workers."""
    if isinstance(exc, BlockingIOError):
        return True
    if isinstance(exc, OSError) and getattr(exc, 'errno', None) in (
            errno.EAGAIN, errno.ENOMEM):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return ('can\'t start new thread' in msg
                or 'cannot allocate memory' in msg
                or 'resource temporarily unavailable' in msg)
    return False


class _ResilientDataLoader(DataLoader):
    """DataLoader that keeps ``num_workers`` normally but survives tight
    per-user process/thread limits (``ulimit -u``).

    If creating the worker iterator fails because the OS refuses a fork or a
    thread, retry the same loader in-process (``num_workers=0``) instead of
    aborting an entire training/evaluation method. Normal runs still use the
    configured number of workers and follow the exact same data order.
    """

    def __init__(self, dataset, **kwargs):
        self._init_kwargs = dict(kwargs)
        super().__init__(dataset, **kwargs)

    def __iter__(self):
        try:
            return super().__iter__()
        except Exception as exc:
            if self.num_workers == 0 or not _is_resource_exhaustion(exc):
                raise
            print(f'[utils.data] DataLoader could not create {self.num_workers} '
                  f'worker(s)/thread(s) ({type(exc).__name__}: {exc}); '
                  f'retrying this loader with num_workers=0.', flush=True)
            gc.collect()
            kwargs = dict(self._init_kwargs)
            kwargs.pop('persistent_workers', None)
            kwargs.pop('prefetch_factor', None)
            kwargs.pop('worker_init_fn', None)
            kwargs['num_workers'] = 0
            return iter(DataLoader(self.dataset, **kwargs))


def _make_loader(dataset, batch_size, shuffle, num_workers, pin_memory, drop_last=False, collate_fn=None):
    kwargs = dict(
        batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=pin_memory,
        drop_last=drop_last,
        generator=get_generator(), worker_init_fn=worker_init_fn,
    )
    if num_workers > 0:
        kwargs['persistent_workers'] = True
        kwargs['prefetch_factor'] = 4
    if collate_fn is not None:
        kwargs['collate_fn'] = collate_fn
    return _ResilientDataLoader(dataset, **kwargs)


class Custom_Dataset(Dataset):
    def __init__(self, images, masks, transform=None, name=None, image_size=None, labels=None):

        self.images = images
        self.masks = masks
        self.name = name
        self.transform = transform
        self.image_size = image_size
        # Optional benign/malignant label per sample (breast-US datasets only).
        self.labels = labels

        self.no_transform = A.Compose([A.ToTensorV2()])
    
    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):

        image_path = self.images[i]
        image = cv2.resize(cv2.cvtColor(cv2.imread(image_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), (self.image_size, self.image_size)) / 255.0
        mask_path = self.masks[i]
        mask = cv2.resize(cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE), (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
        mask = np.expand_dims(binarize_mask(mask, self.name), -1)

        if self.transform:
            aug = self.transform(image=image.astype(np.float32), mask=mask.astype(np.float32))
            image, mask = aug['image'], torch.tensor(aug['mask']).permute(2, 0, 1)
        else:
            aug = self.no_transform(image=image.astype(np.float32), mask=mask.astype(np.float32))
            image = aug['image']
            mask = aug['mask'].permute(2, 0, 1)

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


def get_datasets(name, image_size, transform, filter_blank_gt=True):

    train_x, train_y, valid_x, valid_y, test_x, test_y = [], [], [], [], [], []

    if name == 'OTU':
        OTU_PATH = '/mnt/nvme0/home/utbt/KhoaVM/OTU-2D-Dataset/OTU_2D/'
        with open('/mnt/nvme0/home/utbt/KhoaVM/OTU-2D-Dataset/OTU_2D_850-150-469.json', 'r') as f:
            data = json.load(f)
        for item in data:
            for i in range(len(data[item])):
                if item == 'train':
                    train_x.append(OTU_PATH + str(data[item][i]['image']))
                    train_y.append(OTU_PATH + str(data[item][i]['mask']))
                elif item == 'val':
                    valid_x.append(OTU_PATH + str(data[item][i]['image']))
                    valid_y.append(OTU_PATH + str(data[item][i]['mask']))
                elif item == 'test':
                    test_x.append(OTU_PATH + str(data[item][i]['image']))
                    test_y.append(OTU_PATH + str(data[item][i]['mask']))


    elif name == 'USOVA':
        ANNOTATOR = "ovary_r2"
        VARIANT   = "binary"
        DATASET_ROOT = "/mnt/nvme0/home/utbt/KhoaVM/USOVA3D_Dataset"
        s = '/mnt/nvme0/home/utbt/KhoaVM/USOVA3D_Dataset/split.json'
        with open(s, encoding="utf-8") as f:
            split = json.load(f)
        def get_split(split_name, annotator=ANNOTATOR, variant=VARIANT):
            imgs, masks = [], []
            for _, data in split["split"][split_name].items():
                for img_rel in data["images"]:
                    imgs.append(os.path.join(DATASET_ROOT, img_rel))
                for mask_rel in data["labels"][annotator][variant]:
                    masks.append(os.path.join(DATASET_ROOT, mask_rel))
            return imgs, masks
        train_x, train_y = get_split("train")
        valid_x, valid_y = get_split("val")
        test_x,  test_y  = get_split("test")

        # Skip USOVA samples with completely-blank GT at read time
        # (train/val/test), same as z_SSL. They are neither read nor counted.
        if filter_blank_gt:
            train_x, train_y, n_tr = _filter_blank_pairs(train_x, train_y)
            valid_x, valid_y, n_va = _filter_blank_pairs(valid_x, valid_y)
            test_x, test_y, n_te = _filter_blank_pairs(test_x, test_y)
            print(f"Dataset: {name} | skipped blank-GT samples "
                  f"(train={n_tr}, val={n_va}, test={n_te})")


    elif name == 'OVATUS':
        JSON_PATH = '/mnt/nvme0/home/utbt/KhoaVM/OvaTUS/annotations_split.json'
        BASE = '/mnt/nvme0/home/utbt/KhoaVM/'
        with open(JSON_PATH, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for item in data:
            split = item.get('split', '').lower()
            img = os.path.join(BASE, item.get('file_path_img', ''))
            ann = os.path.join(BASE, item.get('file_path_ann', ''))
            if split == 'train':
                train_x.append(img)
                train_y.append(ann)
            elif split == 'val':
                valid_x.append(img)
                valid_y.append(ann)
            elif split == 'test':
                test_x.append(img)
                test_y.append(ann)


    elif name in ('BUS_UC', 'BUSBRA', 'BUSI_WHU'):
        # Breast-ultrasound datasets. All three use leakage-safe stratified
        # manifests produced by tools/make_breast_splits.py. BUSI_WHU uses the
        # flattened img/ + gt/ layout with case-level (prefix before '-')
        # grouping. Images/masks are resized to `image_size` (256 by default)
        # exactly like OTU / OVATUS.
        KHOAVM = '/mnt/nvme0/home/utbt/KhoaVM'
        with open(os.path.join(KHOAVM, 'splits', f'{name}.json'), 'r', encoding='utf-8') as f:
            manifest = json.load(f)['split']

        labels = {}
        for split_key, xs, ys in (('train', train_x, train_y),
                                  ('val', valid_x, valid_y),
                                  ('test', test_x, test_y)):
            for rec in manifest[split_key]:
                xs.append(os.path.join(KHOAVM, rec['image']))
                ys.append(os.path.join(KHOAVM, rec['mask']))
                labels[xs[-1]] = rec.get('label')

        if filter_blank_gt:
            def _filter_triples(imgs, masks):
                kept_i, kept_m, n_skipped = [], [], 0
                for img_p, mask_p in zip(imgs, masks):
                    if _is_blank_mask(mask_p):
                        n_skipped += 1
                        continue
                    kept_i.append(img_p)
                    kept_m.append(mask_p)
                return kept_i, kept_m, n_skipped
            train_x, train_y, n_tr = _filter_triples(train_x, train_y)
            valid_x, valid_y, n_va = _filter_triples(valid_x, valid_y)
            test_x, test_y, n_te = _filter_triples(test_x, test_y)
            if n_tr or n_va or n_te:
                print(f"Dataset: {name} | skipped blank-GT samples "
                      f"(train={n_tr}, val={n_va}, test={n_te})")

        train_labels = [labels[p] for p in train_x]
        valid_labels = [labels[p] for p in valid_x]
        test_labels = [labels[p] for p in test_x]

        train_dataset = Custom_Dataset(images=train_x, masks=train_y, name=name,
                                       image_size=image_size, transform=transform,
                                       labels=train_labels)
        valid_dataset = Custom_Dataset(images=valid_x, masks=valid_y, name=name,
                                       image_size=image_size, transform=False,
                                       labels=valid_labels)
        test_dataset = Custom_Dataset(images=test_x, masks=test_y, name=name,
                                      image_size=image_size, transform=False,
                                      labels=test_labels)
        print(f"Dataset: {name} | Training data: {len(train_x)} | Validation data: {len(valid_x)} | Testing data: {len(test_x)}")
        return train_dataset, valid_dataset, test_dataset

    elif name in _NEW_DATASET_NAMES:
        KHOAVM = '/mnt/nvme0/home/utbt/KhoaVM'
        with open(os.path.join(KHOAVM, 'splits', f'{name}.json'), 'r', encoding='utf-8') as f:
            manifest = json.load(f)

        # Fixed train/val/test split stored in the manifest by
        # tools/make_new_splits.py (seed 42, 70/15/15). Like the old breast
        # manifests, the loader reads this fixed split and never re-splits
        # based on the runtime/training seed.
        labels = {}
        for split_key, xs, ys in (('train', train_x, train_y),
                                  ('val', valid_x, valid_y),
                                  ('test', test_x, test_y)):
            for rec in manifest['split'][split_key]:
                xs.append(os.path.join(KHOAVM, rec['image']))
                ys.append(os.path.join(KHOAVM, rec['mask']))
                labels[xs[-1]] = rec.get('label')

        if filter_blank_gt:
            train_x, train_y, n_tr = _filter_blank_pairs(train_x, train_y)
            valid_x, valid_y, n_va = _filter_blank_pairs(valid_x, valid_y)
            test_x, test_y, n_te = _filter_blank_pairs(test_x, test_y)
            if n_tr or n_va or n_te:
                print(f"Dataset: {name} | skipped blank-GT samples "
                      f"(train={n_tr}, val={n_va}, test={n_te})")

        train_labels = [labels[p] for p in train_x]
        valid_labels = [labels[p] for p in valid_x]
        test_labels = [labels[p] for p in test_x]

        train_dataset = Custom_Dataset(images=train_x, masks=train_y, name=name,
                                       image_size=image_size, transform=transform,
                                       labels=train_labels)
        valid_dataset = Custom_Dataset(images=valid_x, masks=valid_y, name=name,
                                       image_size=image_size, transform=False,
                                       labels=valid_labels)
        test_dataset = Custom_Dataset(images=test_x, masks=test_y, name=name,
                                      image_size=image_size, transform=False,
                                      labels=test_labels)
        print(f"Dataset: {name} | Training data: {len(train_x)} | Validation data: {len(valid_x)} | Testing data: {len(test_x)}")
        return train_dataset, valid_dataset, test_dataset

    
    print(f"Dataset: {name} | Training data: {len(train_x)} | Validation data: {len(valid_x)} | Testing data: {len(test_x)}")

    train_dataset = Custom_Dataset(images=train_x, masks=train_y, name=name, image_size=image_size, transform=transform)
    valid_dataset = Custom_Dataset(images=valid_x, masks=valid_y, name=name, image_size=image_size, transform=False)
    test_dataset = Custom_Dataset(images=test_x, masks=test_y, name=name, image_size=image_size, transform=False)
  
    return train_dataset, valid_dataset, test_dataset


class _SourceValDataset(Dataset):
    def __init__(self, source_name, image_size):
        _, valid_ds, _ = get_datasets(name=source_name, image_size=image_size, transform=None)
        self.images = valid_ds.images
        self.masks = valid_ds.masks
        self.image_size = image_size
        self.name = source_name

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        from utils.data_io import read_image_mask
        return read_image_mask(self.images[i], self.masks[i], self.image_size, dataset=self.name)


class _TargetDataset(Dataset):
    def __init__(self, target_name, image_size=256, split='test'):
        _, _, test_ds = get_datasets(name=target_name, image_size=image_size, transform=None)
        self.images = test_ds.images
        self.masks = test_ds.masks
        self.image_size = image_size
        self.name = target_name

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        from utils.data_io import read_image_mask
        return read_image_mask(self.images[i], self.masks[i], self.image_size, dataset=self.name)


def get_source_val_loader(source_name, image_size, batch_size, num_workers, pin_memory):
    dataset = _SourceValDataset(source_name, image_size)
    return _make_loader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
    )


def get_target_loader(target_name, image_size, batch_size, num_workers, pin_memory, split='test'):
    dataset = _TargetDataset(target_name, image_size, split=split)
    return _make_loader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
    )


def get_dataloaders(name, image_size, transform, batch_size, num_workers, pin_memory):
    train_dataset, valid_dataset, test_dataset = get_datasets(name=name, image_size=image_size, transform=transform)
    train_loader = _make_loader(train_dataset, batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory, drop_last=True)
    valid_loader = _make_loader(valid_dataset, batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    test_loader = _make_loader(test_dataset, batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    return train_loader, valid_loader, test_loader
