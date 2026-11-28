"""Loading images and preprocessing
"""

import re
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import tifffile
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image

# Chosen values, used for training as described in the thesis
CFP_SIZE = 1536
OCT_SIZE = 512
OCT_SLICES = 18

# hard coded values, we calculated those on the full dataset and used them for training
CFP_MEAN = (0.4067157506942749, 0.1997646540403366, 0.055519577115774155)
CFP_STD = (0.27570641040802, 0.15506680309772491, 0.08354365825653076)
OCT_MEAN = (0.2816139757633209,)
OCT_STD = (0.08556652814149857,)


###############################
### Loading

def load_cfp(path):
    image = cv2.imread(str(path))
    if image is not None:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        image = Image.open(path).convert("RGB")
        return np.ascontiguousarray(image)


def natural_key(path):
    key = []
    for t in re.split(r"(\d+)", Path(path).name):
        if t.isdigit():
            key.append(int(t))
        else:
            key.append(t.lower())
    return key


def select_oct_slices(paths, n_slices=OCT_SLICES):
    scans = []
    for p in paths:
        if "enface" not in Path(p).stem.lower():
            scans.append(p)
    scans = sorted(scans, key=natural_key)

    if len(scans) <= n_slices + 1:
        return scans[:n_slices]

    selected = []
    for i in range(n_slices):
        index = round(i * (len(scans) - 1) / (n_slices - 1))
        selected.append(scans[index])
    return selected


def _read_bscan(path):
    path = str(path)
    if path.lower().endswith((".tif", ".tiff")):
        image = tifffile.imread(path)
    else:
        image = cv2.imread(path, cv2.IMREAD_UNCHANGED)

    if image.ndim == 3:
        image = cv2.cvtColor(image[..., :3], cv2.COLOR_BGR2GRAY)

    if np.issubdtype(image.dtype, np.integer):
        image = image.astype(np.float32) / np.iinfo(image.dtype).max
    return image.astype(np.float32)


def oct_slice_sources(paths, n_slices=OCT_SLICES):
    scans = select_oct_slices(paths, n_slices)
    n = len(scans)
    if n == 0:
        return []

    copies = [1] * n
    order = sorted(range(n), key=lambda i: abs(i - n // 2))
    n_missing = n_slices - n
    for i in range(n_missing):
        copies[order[i % n]] += 1

    sources = []
    for path, c in zip(scans, copies):
        for _ in range(c):
            sources.append(path)
    return sources


def load_oct(paths, n_slices=OCT_SLICES):
    sources = oct_slice_sources(paths, n_slices)
    if not sources:
        raise ValueError("No OCT B-scan found.")
    images = {}
    for path in sources:
        if path not in images:
            images[path] = _read_bscan(path)
    return [images[path] for path in sources]


###############################
### Transforms

def center_square_crop(image, **kwargs):
    h, w = image.shape[:2]
    half = min(h, w) // 2
    cy = h // 2
    cx = w // 2
    return image[cy - half:cy + half, cx - half:cx + half]


def transform(modality, augment=False, crop_scale=0.5):
    if modality == "cfp":
        steps = [
            A.Lambda(image=center_square_crop),
            A.PadIfNeeded(CFP_SIZE, CFP_SIZE, border_mode=cv2.BORDER_CONSTANT, fill=0),
        ]
        if augment:
            steps += [
                A.RandomResizedCrop(size=(CFP_SIZE, CFP_SIZE),
                                    scale=(crop_scale, 1.0),
                                    interpolation=cv2.INTER_LINEAR),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.OneOf([A.RandomBrightnessContrast(),
                         A.HueSaturationValue(),
                         A.RandomGamma(),
                         A.CLAHE()], p=0.4),
                A.OneOf([A.MultiplicativeNoise(),
                         A.AdvancedBlur(),
                         A.Sharpen()], p=0.4),
            ]
        else:
            steps.append(A.Resize(CFP_SIZE, CFP_SIZE, interpolation=cv2.INTER_LINEAR))
        steps += [A.Normalize(mean=CFP_MEAN, std=CFP_STD), ToTensorV2()]

    else:
        steps = [
            A.PadIfNeeded(OCT_SIZE, OCT_SIZE, border_mode=cv2.BORDER_CONSTANT, fill=0),
            A.Resize(OCT_SIZE, OCT_SIZE, interpolation=cv2.INTER_LINEAR),
        ]
        if augment:
            steps += [
                A.ElasticTransform(p=0.3, alpha=80, sigma=10),
                A.CoarseDropout(p=0.3),
                A.OneOf([A.RandomBrightnessContrast(),
                         A.RandomGamma(gamma_limit=(50, 100))], p=0.4),
                A.OneOf([A.MultiplicativeNoise(multiplier=(0.8, 1.2)),
                         A.AdvancedBlur(),
                         A.Sharpen()], p=0.4),
            ]
        steps += [A.Normalize(mean=OCT_MEAN, std=OCT_STD), ToTensorV2()]

    return A.Compose(steps)


def to_tensor(modality, image, transform):
    if modality == "oct":
        slices = []
        for s in image:
            slices.append(transform(image=s)["image"])
        return torch.cat(slices, dim=0)
    else:
        return transform(image=image)["image"]
