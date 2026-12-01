"""
Build train/val/test split CSVs from a raw MP-IDB download.

IMPORTANT — verify before running: I haven't inspected an actual MP-IDB
download (no dataset host is reachable from this sandbox), so the glob
patterns below are my best inference from the dataset's public
documentation, not a confirmed folder listing. Before running this for
real: unzip the dataset, run `find . -maxdepth 3` yourself, and adjust
IMAGE_GLOB / MASK_GLOB / the stem-matching logic below to match what you
actually see. Don't trust this blindly — 10 minutes of checking now saves
hours of silently-wrong splits later.

Expected (unverified) layout per the dataset README:
    MP-IDB/
      Falciparum/  img/*.jpg   GT/*.png
      Malariae/    img/*.jpg   GT/*.png
      Ovale/       img/*.jpg   GT/*.png
      Vivax/       img/*.jpg   GT/*.png

Usage:
    python prepare_mpidb.py --raw-root /path/to/MP-IDB --out-root ./data/mpidb
"""
import json
import numpy as np
import base64
import zlib
import io
import argparse
import csv
import random
import shutil
from PIL import Image
from pathlib import Path


def json_to_binary_mask(json_path: Path, out_path: Path):
    """
    Reads a Supervisely format JSON annotation file and generates a binary PNG mask.
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
        
    # Extract main image dimensions
    height = data['size']['height']
    width = data['size']['width']
    
    # Create a blank black mask for the whole image
    mask = np.zeros((height, width), dtype=np.uint8)
    
    # Iterate through objects to decode and draw the bitmaps
    for obj in data.get('objects', []):
        if obj.get('geometryType') == 'bitmap':
            # Get the top-left x and y coordinates
            x, y = obj['bitmap']['origin']
            
            # Decode the zlib compressed base64 string
            b64_data = obj['bitmap']['data']
            compressed_bytes = base64.b64decode(b64_data)
            decompressed_bytes = zlib.decompress(compressed_bytes)
            
            # Load the decompressed bytes as an image
            obj_mask_img = Image.open(io.BytesIO(decompressed_bytes))
            obj_mask = np.array(obj_mask_img)
            
            # Extract just the first channel if it happens to be RGB/RGBA
            if obj_mask.ndim > 2:
                obj_mask = obj_mask[:, :, 0]
                
            # Get the dimensions of this specific parasite mask
            h_obj, w_obj = obj_mask.shape
            
            # Find the foreground pixels and paste them onto the main mask
            bool_obj_mask = obj_mask > 0
            mask[y:y+h_obj, x:x+w_obj][bool_obj_mask] = 255
            
    # Save the resulting binary mask
    Image.fromarray(mask).save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", required=True, help="Path to the unzipped MP-IDB download")
    ap.add_argument("--out-root", default="./data/mpidb", help="Where to write processed images/masks/splits")
    ap.add_argument("--image-glob", default="*/img/*.jpg",
                     help="Glob (relative to raw-root) for original images")
    ap.add_argument("--mask-glob", default="ds/ann/*.json",
                     help="Glob (relative to raw-root) for ground-truth masks")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw_root = Path(args.raw_root)
    out_root = Path(args.out_root)
    (out_root / "images").mkdir(parents=True, exist_ok=True)
    (out_root / "masks").mkdir(parents=True, exist_ok=True)

    images = sorted(raw_root.glob(args.image_glob))
    masks = {m.name: m for m in raw_root.glob(args.mask_glob)}

    if len(images) == 0:
        raise SystemExit(
            f"No images matched '{args.image_glob}' under {raw_root}. "
            f"Run `find {raw_root} -maxdepth 3` and fix --image-glob/--mask-glob."
        )

    pairs = []
    skipped = []
    for img_path in images:
        mask_path = masks.get(img_path.name + ".json")
        if mask_path is None:
            skipped.append(img_path.name)
            continue
        img_out = out_root / "images" / img_path.name
        mask_out = out_root / "masks" / (img_path.stem + ".png")
        shutil.copy(img_path, img_out)
        json_to_binary_mask(mask_path, mask_out)
        pairs.append((f"images/{img_out.name}", f"masks/{mask_out.name}"))

    if skipped:
        print(f"[prepare_mpidb] WARNING: {len(skipped)} images had no matching "
              f"mask by stem name and were skipped, e.g.: {skipped[:5]}")
    print(f"[prepare_mpidb] Matched {len(pairs)} image/mask pairs.")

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
        print(f"[prepare_mpidb] {name}: {len(split)} pairs -> {out_root / (name + '.csv')}")


if __name__ == "__main__":
    main()
