import os

import cv2
import numpy as np
import torch

# Dataset-specific mask binarization thresholds for newly added datasets.
# A threshold of 0 keeps legacy behavior: every non-zero pixel is foreground
# (equivalent to the old ``mask == 0 -> 0, else 1`` rule).
MASK_THRESHOLDS = {
    'TN3K': 127,
}


def infer_mask_dataset(mask_path):
    """Infer a threshold-bearing dataset from its mask path when not passed.

    This keeps legacy DG method wrappers (which call read_image_mask/load_mask
    without a dataset argument) correct for new datasets such as TN3K while
    leaving old dataset paths unchanged.
    """
    if mask_path is None:
        return None
    norm = os.path.normpath(os.path.abspath(str(mask_path))).replace('\\', '/')
    for name, thr in MASK_THRESHOLDS.items():
        if thr > 0 and f'/{name}/' in norm:
            return name
    return None


def mask_threshold(dataset=None):
    return MASK_THRESHOLDS.get(dataset, 0)


def binarize_mask(mask, dataset=None):
    thr = mask_threshold(dataset)
    if thr > 0:
        return (mask > thr).astype(np.float32)
    return np.where(mask == 0, 0.0, 1.0).astype(np.float32)


def load_image(image_path, image_size):
    img = cv2.cvtColor(cv2.imread(image_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (image_size, image_size)).astype(np.float32) / 255.0
    return img


def load_mask(mask_path, image_size, dataset=None):
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.resize(mask, (image_size, image_size), interpolation=cv2.INTER_NEAREST)
    if dataset is None:
        dataset = infer_mask_dataset(mask_path)
    mask = binarize_mask(mask, dataset)
    return mask


def img_to_tensor(img):
    return torch.from_numpy(img).permute(2, 0, 1)


def mask_to_tensor(mask):
    return torch.from_numpy(mask).unsqueeze(0)


def read_image_mask(image_path, mask_path, image_size, dataset=None):
    img = load_image(image_path, image_size)
    mask_ = load_mask(mask_path, image_size, dataset=dataset)
    return img_to_tensor(img), mask_to_tensor(mask_)
