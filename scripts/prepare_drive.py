"""
Build train/val/test split CSVs from a raw DRIVE download.

Verified structure (unlike the MP-IDB script, this is checked against
public documentation of the actual dataset, not inferred): DRIVE ships as
training/ and test/ folders, each containing images/ (.tif), 1st_manual/
(.gif vessel ground truth), and mask/ (.gif field-of-view mask — NOT the
segmentation target, don't confuse the two). 20 images in each split.

Still worth a quick `find <raw-root> -maxdepth 3` before running — exact
subfolder capitalization and filename suffixes vary slightly between
mirrors of this dataset.

DRIVE has only 20 training images total — smaller than MP-IDB. This script
carves a small validation split out of those 20 (default 4) and keeps the
official 20-image test set separate as held-out test data, matching how
DRIVE is normally used in papers (train on the training split, report on
the official test split — not a scheme this script invents).

Usage:
    python prepare_drive.py --raw-root /path/to/DRIVE --out-root ./data/drive
"""
import argparse
import csv
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


def binarize_mask(mask_path: Path, out_path: Path):
    m = np.array(Image.open(mask_path).convert("L"))
    binary = (m > 0).astype(np.uint8) * 255
    Image.fromarray(binary).save(out_path)


def process_split(raw_root: Path, split_name: str, out_root: Path,
                   image_glob: str, mask_glob: str):
    """split_name is 'training' or 'test' — DRIVE's own folder names."""
    images = sorted(raw_root.glob(image_glob))
    masks = {m.stem.split("_")[0]: m for m in raw_root.glob(mask_glob)}
    # DRIVE filenames are typically like "21_training.tif" / "21_manual1.gif"
    # — matched here by the leading number, not the full stem, since the
    # image/mask suffix differs. Verify this matches your actual download;
    # adjust the split("_")[0] logic if filenames differ.

    pairs = []
    skipped = []
    for img_path in images:
        key = img_path.stem.split("_")[0]
        mask_path = masks.get(key)
        if mask_path is None:
            skipped.append(img_path.name)
            continue
        img_out = out_root / "images" / f"{split_name}_{img_path.stem}.png"
        mask_out = out_root / "masks" / f"{split_name}_{img_path.stem}.png"
        # Convert from .tif/.gif to .png for consistency with the rest of
        # the pipeline — PIL handles both formats natively.
        Image.open(img_path).convert("RGB").save(img_out)
        binarize_mask(mask_path, mask_out)
        pairs.append((f"images/{img_out.name}", f"masks/{mask_out.name}"))

    if skipped:
        print(f"[prepare_drive] WARNING ({split_name}): {len(skipped)} images "
              f"had no matching mask, e.g.: {skipped[:5]}")
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", required=True, help="Path to the unzipped DRIVE download")
    ap.add_argument("--out-root", default="./data/drive")
    ap.add_argument("--train-image-glob", default="training/images/*.tif")
    ap.add_argument("--train-mask-glob", default="training/1st_manual/*.gif")
    ap.add_argument("--test-image-glob", default="test/images/*.tif")
    ap.add_argument("--test-mask-glob", default="test/1st_manual/*.gif")
    ap.add_argument("--n-val", type=int, default=4,
                     help="How many of the 20 training images to hold out for "
                          "validation/checkpoint selection. Small on purpose — "
                          "there are only 20 total.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw_root = Path(args.raw_root)
    out_root = Path(args.out_root)
    (out_root / "images").mkdir(parents=True, exist_ok=True)
    (out_root / "masks").mkdir(parents=True, exist_ok=True)

    train_pairs_all = process_split(raw_root, "training", out_root,
                                     args.train_image_glob, args.train_mask_glob)
    test_pairs = process_split(raw_root, "test", out_root,
                                args.test_image_glob, args.test_mask_glob)

    if len(train_pairs_all) == 0:
        raise SystemExit(
            f"No training images matched under {raw_root}. Run "
            f"`find {raw_root} -maxdepth 3` and fix --train-image-glob/--train-mask-glob."
        )

    random.seed(args.seed)
    random.shuffle(train_pairs_all)
    val_pairs = train_pairs_all[:args.n_val]
    train_pairs = train_pairs_all[args.n_val:]

    for name, split in [("train", train_pairs), ("val", val_pairs), ("test", test_pairs)]:
        with open(out_root / f"{name}.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image", "mask"])
            writer.writerows(split)
        print(f"[prepare_drive] {name}: {len(split)} pairs -> {out_root / (name + '.csv')}")

    print(f"[prepare_drive] NOTE: only {len(train_pairs)} images for actual "
          f"training — expect noisier/faster-converging runs than MP-IDB. "
          f"Consider more aggressive augmentation given how little data this is.")


if __name__ == "__main__":
    main()
