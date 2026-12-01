"""
Build train/val/test split CSVs from a raw ACDC download.

Standard protocol, confirmed against the TransUNet paper and multiple
follow-up papers (not guessed): labels are background=0, RV=1, Myo=2, LV=3.
Split is by PATIENT, not by slice (70/10/20 cases — slices from the same
patient are highly correlated, splitting by slice would leak information).
Only ED and ES frames have ground truth; other frames in the cine sequence
are unlabeled and skipped.

Still worth a `find <raw-root> -maxdepth 2` before running — I haven't
inspected an actual download, this is built from documented convention:
    patient001/
      patient001_frame01.nii.gz       (image volume, frame 1)
      patient001_frame01_gt.nii.gz    (label volume, frame 1)
      patient001_frame12.nii.gz       (image volume, frame 12 — frame
                                        numbers for ED/ES vary per patient)
      patient001_frame12_gt.nii.gz
      Info.cfg                         (lists which frame numbers are ED/ES)
    patient002/
      ...

This script processes every *_gt.nii.gz it finds (i.e. every frame that
HAS ground truth — in practice this is ED+ES for each patient) rather than
parsing Info.cfg, which is simpler and gets the same frames in practice.

Usage:
    python prepare_acdc.py --raw-root /path/to/ACDC --out-root ./data/acdc
"""
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import nibabel as nib
from PIL import Image


def normalize_slice(slice_2d: np.ndarray) -> np.ndarray:
    """MRI intensities aren't in a fixed 0-255 range like natural images —
    normalize per-slice (min-max) before converting to uint8, standard
    practice for this kind of data.
    """
    lo, hi = slice_2d.min(), slice_2d.max()
    if hi - lo < 1e-6:
        return np.zeros_like(slice_2d, dtype=np.uint8)
    normed = (slice_2d - lo) / (hi - lo)
    return (normed * 255).astype(np.uint8)


def process_patient(patient_dir: Path, out_root: Path, min_fg_pixels: int):
    """Returns list of (image_rel_path, mask_rel_path) for every valid
    (non-blank) slice across every labeled frame for this patient.
    """
    pairs = []
    gt_files = sorted(patient_dir.glob("*_gt.nii.gz"))
    for gt_path in gt_files:
        img_path = Path(str(gt_path).replace("_gt.nii.gz", ".nii.gz"))
        if not img_path.exists():
            print(f"[prepare_acdc] WARNING: no matching image for {gt_path.name}, skipping")
            continue

        img_vol = nib.load(str(img_path)).get_fdata()   # [H, W, num_slices]
        gt_vol = nib.load(str(gt_path)).get_fdata().astype(np.int64)

        frame_only = gt_path.stem.replace(".nii", "").replace("_gt", "").split("_")[-1]
        patient_id = patient_dir.name

        for s in range(img_vol.shape[2]):
            mask_slice = gt_vol[:, :, s]
            # Skip slices with no labeled foreground at all (common at the
            # very top/bottom of the heart's extent) — standard practice,
            # avoids wasting training capacity on empty targets.
            if (mask_slice > 0).sum() < min_fg_pixels:
                continue

            img_slice = normalize_slice(img_vol[:, :, s])
            img_out_name = f"{patient_id}_{frame_only}_slice{s:03d}.png"
            mask_out_name = f"{patient_id}_{frame_only}_slice{s:03d}.png"

            # RGB for compatibility with the rest of the pipeline (expects
            # 3-channel input) — MRI is single-channel, so just replicate.
            Image.fromarray(img_slice).convert("RGB").save(out_root / "images" / img_out_name)
            # Mask stays single-channel with raw integer labels (0-3) —
            # NOT binarized, unlike every other prepare_*.py script so far.
            Image.fromarray(mask_slice.astype(np.uint8)).save(out_root / "masks" / mask_out_name)

            pairs.append((f"images/{img_out_name}", f"masks/{mask_out_name}"))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", required=True, help="Path to the unzipped ACDC download")
    ap.add_argument("--out-root", default="./data/acdc")
    ap.add_argument("--patient-glob", default="patient*",
                     help="Glob for patient folders relative to raw-root")
    ap.add_argument("--n-train", type=int, default=70)
    ap.add_argument("--n-val", type=int, default=10)
    ap.add_argument("--n-test", type=int, default=20)
    ap.add_argument("--min-fg-pixels", type=int, default=10,
                     help="Skip slices with fewer than this many labeled "
                          "foreground pixels (filters near-empty slices)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw_root = Path(args.raw_root)
    out_root = Path(args.out_root)
    (out_root / "images").mkdir(parents=True, exist_ok=True)
    (out_root / "masks").mkdir(parents=True, exist_ok=True)

    patient_dirs = sorted([p for p in raw_root.glob(args.patient_glob) if p.is_dir()])
    if len(patient_dirs) == 0:
        raise SystemExit(
            f"No patient folders matched '{args.patient_glob}' under {raw_root}. "
            f"Run `find {raw_root} -maxdepth 2` and check the actual folder layout."
        )
    print(f"[prepare_acdc] Found {len(patient_dirs)} patient folders.")

    random.seed(args.seed)
    random.shuffle(patient_dirs)
    needed = args.n_train + args.n_val + args.n_test
    if len(patient_dirs) < needed:
        print(f"[prepare_acdc] WARNING: found {len(patient_dirs)} patients but "
              f"{needed} requested ({args.n_train}+{args.n_val}+{args.n_test}) — "
              f"scaling splits down proportionally.")
        scale = len(patient_dirs) / needed
        args.n_train, args.n_val = int(args.n_train * scale), int(args.n_val * scale)
        args.n_test = len(patient_dirs) - args.n_train - args.n_val

    splits_patients = {
        "train": patient_dirs[:args.n_train],
        "val": patient_dirs[args.n_train:args.n_train + args.n_val],
        "test": patient_dirs[args.n_train + args.n_val:args.n_train + args.n_val + args.n_test],
    }

    for name, patients in splits_patients.items():
        pairs = []
        for p in patients:
            pairs.extend(process_patient(p, out_root, args.min_fg_pixels))
        with open(out_root / f"{name}.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image", "mask"])
            writer.writerows(pairs)
        print(f"[prepare_acdc] {name}: {len(patients)} patients, {len(pairs)} slices "
              f"-> {out_root / (name + '.csv')}")

    print("[prepare_acdc] Train with --num-classes 4 (background, RV, Myo, LV).")
    print("[prepare_acdc] NOTE: this gives per-slice 2D evaluation, matching our "
          "own cross-dataset ablation comparisons. Literature-exact ACDC numbers "
          "are reported at the 3D-volume level (slices stacked back into volumes "
          "before computing Dice) — that reconstruction isn't built yet; this script "
          "only gets you to a trainable, internally-valid dataset.")


if __name__ == "__main__":
    main()
