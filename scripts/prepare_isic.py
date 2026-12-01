"""
Build train/val/test split CSVs from a raw ISIC 2018 Task 1 download.

Verified against public documentation of the actual challenge data (not
guessed): 2,594 training images (.jpg) with matching ground truth masks
(.png), standard naming ISIC_XXXXXXX.jpg / ISIC_XXXXXXX_segmentation.png.
Image sizes vary widely (~600x450 up to several thousand pixels) — not a
problem, the pipeline resizes to --img-size regardless.

Important: the official challenge validation/test sets often do NOT have
publicly released ground truth (it was a competition with held-out
labels) — same situation as MP-IDB. This script only uses the 2,594
training images, which do have reliable ground truth, and does its own
train/val/test split, matching how most papers handle this dataset rather
than assuming official splits are usable.

Still worth a quick `find <raw-root> -maxdepth 2` before running — exact
top-level folder names differ slightly between the official challenge site
and common mirrors (Kaggle, HyperAI, etc.).

Usage:
    python prepare_isic.py --raw-root /path/to/ISIC2018 --out-root ./data/isic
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", required=True, help="Path to the unzipped ISIC 2018 download")
    ap.add_argument("--out-root", default="./data/isic")
    ap.add_argument("--image-glob", default="*Training_Input*/*.jpg",
                     help="Glob for training images relative to raw-root")
    ap.add_argument("--mask-glob", default="*Training_GroundTruth*/*.png",
                     help="Glob for ground-truth masks relative to raw-root")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw_root = Path(args.raw_root)
    out_root = Path(args.out_root)
    (out_root / "images").mkdir(parents=True, exist_ok=True)
    (out_root / "masks").mkdir(parents=True, exist_ok=True)

    images = sorted(raw_root.glob(args.image_glob))
    # Standard ISIC naming: ISIC_0000000.jpg <-> ISIC_0000000_segmentation.png
    # Matched by stripping the "_segmentation" suffix from the mask stem.
    masks = {m.stem.replace("_segmentation", ""): m for m in raw_root.glob(args.mask_glob)}

    if len(images) == 0:
        raise SystemExit(
            f"No images matched '{args.image_glob}' under {raw_root}. "
            f"Run `find {raw_root} -maxdepth 2` and fix --image-glob/--mask-glob."
        )

    pairs = []
    skipped = []
    for img_path in images:
        mask_path = masks.get(img_path.stem)
        if mask_path is None:
            skipped.append(img_path.name)
            continue
        img_out = out_root / "images" / f"{img_path.stem}.png"
        mask_out = out_root / "masks" / f"{img_path.stem}.png"
        # Standardize to .png on the way in (source images are .jpg) for
        # consistency with the rest of the pipeline.
        Image.open(img_path).convert("RGB").save(img_out)
        binarize_mask(mask_path, mask_out)
        pairs.append((f"images/{img_out.name}", f"masks/{mask_out.name}"))

    if skipped:
        print(f"[prepare_isic] WARNING: {len(skipped)} images had no matching "
              f"mask by ID, e.g.: {skipped[:5]}")
    print(f"[prepare_isic] Matched {len(pairs)} image/mask pairs "
          f"(expect ~2594 if the full training set downloaded correctly).")

    random.seed(args.seed)
    random.shuffle(pairs)
    n = len(pairs)
    n_val = int(n * args.val_frac)
    n_test = int(n * args.test_frac)
    val_pairs = pairs[:n_val]
    test_pairs = pairs[n_val:n_val + n_test]
    train_pairs = pairs[n_val + n_test:]

    for name, split in [("train", train_pairs), ("val", val_pairs), ("test", test_pairs)]:
        with open(out_root / f"{name}.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image", "mask"])
            writer.writerows(split)
        print(f"[prepare_isic] {name}: {len(split)} pairs -> {out_root / (name + '.csv')}")


if __name__ == "__main__":
    main()
