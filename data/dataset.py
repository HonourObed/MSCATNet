"""
Unified segmentation Dataset — deliberately model-agnostic so the exact same
data feeds MSCATNet, TransUNet, and UCTransNet. Don't write a separate loader
per baseline; that's how train/val splits quietly drift apart between runs.

Expects a split CSV with columns: image,mask — both relative paths from
`data_root`. Use prepare_mpidb.py to generate these from a raw MP-IDB
download; this class doesn't care which dataset produced the CSV as long as
images and masks are the same filename convention.
"""
import csv
import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


class SegmentationDataset(Dataset):
    def __init__(self, data_root: str, split_csv: str, img_size: int = 224,
                 augment: bool = False, num_classes: int = 2):
        self.data_root = Path(data_root)
        self.img_size = img_size
        self.augment = augment
        self.num_classes = num_classes

        self.pairs = []
        with open(split_csv, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.pairs.append((row["image"], row["mask"]))

        if len(self.pairs) == 0:
            raise ValueError(f"No entries found in {split_csv} — check the CSV "
                              f"has 'image,mask' header + rows.")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]
        image = Image.open(self.data_root / img_path).convert("RGB")
        mask = Image.open(self.data_root / mask_path).convert("L")

        image = TF.resize(image, [self.img_size, self.img_size])
        mask = TF.resize(mask, [self.img_size, self.img_size],
                          interpolation=TF.InterpolationMode.NEAREST)

        if self.augment:
            if np.random.rand() < 0.5:
                image = TF.hflip(image); mask = TF.hflip(mask)
            if np.random.rand() < 0.5:
                image = TF.vflip(image); mask = TF.vflip(mask)
            if np.random.rand() < 0.5:
                angle = float(np.random.uniform(-15, 15))
                image = TF.rotate(image, angle)
                mask = TF.rotate(mask, angle,
                                  interpolation=TF.InterpolationMode.NEAREST)

        image_t = TF.to_tensor(image)
        image_t = TF.normalize(image_t, mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225])

        mask_np = np.array(mask)
        # Binary semantic mask assumption: >0 pixel value = foreground
        # (parasite). If your mask export uses a different convention
        # (e.g. per-instance IDs), binarize in prepare_mpidb.py BEFORE
        # this class sees it, not here — keep this class dumb and generic.
        mask_np = (mask_np > 0).astype(np.int64)
        mask_t = torch.from_numpy(mask_np)

        return image_t, mask_t


def _worker_init_fn(worker_id):
    """Without this, each DataLoader worker process inherits numpy's RNG
    state unpredictably, so the hflip/vflip/rotate calls in __getitem__
    (which use np.random directly) stay non-reproducible even after
    torch.manual_seed — a fixed seed only controls the main process.
    Derive each worker's seed from torch's initial_seed (set once per
    epoch by the main process) so augmentation is reproducible too.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_loaders(data_root, train_csv, val_csv, img_size=224, batch_size=8,
                  num_workers=2, num_classes=2, seed=None):
    from torch.utils.data import DataLoader
    train_ds = SegmentationDataset(data_root, train_csv, img_size,
                                    augment=True, num_classes=num_classes)
    val_ds = SegmentationDataset(data_root, val_csv, img_size,
                                  augment=False, num_classes=num_classes)

    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, drop_last=True,
                               worker_init_fn=_worker_init_fn if num_workers > 0 else None,
                               generator=generator)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers,
                             worker_init_fn=_worker_init_fn if num_workers > 0 else None)
    return train_loader, val_loader
