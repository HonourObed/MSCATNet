"""
Unified training loop. Same script trains TransUNet, UCTransNet, and (once
built) MSCATNet — only --model changes. This is what makes the baseline
comparison apples-to-apples: identical data pipeline, loss, optimizer
schedule, and eval code for every architecture.

Example:
    python train.py --model transunet --data-root ./data/mpidb \
        --train-csv ./data/mpidb/train.csv --val-csv ./data/mpidb/val.csv \
        --epochs 100 --batch-size 8 --img-size 224 --out-dir ./runs/transunet
"""
import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from data.dataset import make_loaders
from models.registry import get_model
from utils.metrics import evaluate_batch, aggregate, count_params, count_flops


def set_seed(seed: int):
    """Covers all three RNGs that actually matter here: Python's random and
    numpy (used by dataset augmentation), and torch (model init, dropout,
    DataLoader shuffling). cudnn.deterministic trades some speed for
    reproducible conv algorithm selection — without it, GPU runs can still
    drift between identical-seed runs. Necessary for a real reproducibility
    fix, not just torch.manual_seed on its own.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_param_groups(model, base_lr, backbone_lr_mult):
    """Splits parameters into pretrained-backbone vs. freshly-initialized
    groups when the model exposes .cnn/.vit (MSCATNet's structure) — the
    backbone group gets a lower LR by default (backbone_lr_mult < 1),
    since it already has useful ImageNet features and large updates there
    risk destroying them, while the fresh fusion/attention/decoder layers
    need the full LR to learn from scratch in a small number of epochs.
    Falls back to a single param group (old behavior, backbone_lr_mult
    ignored) for TransUNet/UCTransNet, which don't share this structure
    and whose baseline numbers are already locked in.
    """
    if backbone_lr_mult == 1.0 or not (hasattr(model, "cnn") and hasattr(model, "vit")):
        return [{"params": model.parameters(), "lr": base_lr}]

    backbone_params, other_params = [], []
    backbone_modules = (model.cnn, model.vit)
    backbone_param_ids = set()
    for m in backbone_modules:
        for p in m.parameters():
            backbone_param_ids.add(id(p))
    for p in model.parameters():
        (backbone_params if id(p) in backbone_param_ids else other_params).append(p)

    return [
        {"params": backbone_params, "lr": base_lr * backbone_lr_mult},
        {"params": other_params, "lr": base_lr},
    ]


def warmup_cosine_lambda(epoch, warmup_epochs, total_epochs):
    """Multiplicative LR scale for one epoch: linear ramp 0->1 over the
    warmup, then cosine decay 1->0 over the rest. warmup_epochs=0 reduces
    to plain cosine annealing — the old behavior, unchanged, when this
    flag isn't used.
    """
    if warmup_epochs > 0 and epoch < warmup_epochs:
        return (epoch + 1) / warmup_epochs
    decay_epochs = max(total_epochs - warmup_epochs, 1)
    progress = (epoch - warmup_epochs) / decay_epochs
    return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


def dice_loss(logits, target, eps=1e-6):
    probs = torch.softmax(logits, dim=1)
    num_classes = probs.shape[1]
    target_onehot = torch.nn.functional.one_hot(target, num_classes).permute(0, 3, 1, 2).float()
    inter = (probs * target_onehot).sum(dim=(2, 3))
    union = probs.sum(dim=(2, 3)) + target_onehot.sum(dim=(2, 3))
    dice = (2 * inter + eps) / (union + eps)
    return 1 - dice.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["transunet", "uctransnet", "mscatnet"])
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--val-csv", required=True)
    ap.add_argument("--num-classes", type=int, default=2)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-epochs", type=int, default=0,
                     help="Linear LR warmup before cosine decay. Default 0 = "
                          "old behavior (plain cosine from epoch 1), unchanged "
                          "unless explicitly set. Motivated by the early-peak-"
                          "then-decline pattern seen in every MSCATNet ablation "
                          "row so far — try 5 as a starting point.")
    ap.add_argument("--backbone-lr-mult", type=float, default=1.0,
                     help="MSCATNet only (falls back to 1.0/no-op for the "
                          "baselines): multiplier on the base LR for the "
                          "pretrained CNN+ViT backbone params, applied "
                          "separately from the fresh fusion/attention/decoder "
                          "layers. Default 1.0 = old behavior, single LR for "
                          "everything. Try 0.1 to protect pretrained features "
                          "from large early updates.")
    ap.add_argument("--ce-weight", type=float, default=0.5,
                     help="Weight on CE loss; (1 - ce_weight) goes to Dice loss.")
    ap.add_argument("--use-scl", action="store_true",
                     help="MSCATNet only: enable the Semantic Calibration Layer (ablation row A2+).")
    ap.add_argument("--use-mscatf", action="store_true",
                     help="MSCATNet only: enable Multi-Scale Cross-Attention Fusion, coarse branch (ablation row A3+).")
    ap.add_argument("--use-mscatf-fine", action="store_true",
                     help="MSCATNet only: also enable the fine-token attention branch (ablation row A4). Requires --use-mscatf.")
    ap.add_argument("--use-bats", action="store_true",
                     help="MSCATNet only: enable the Boundary-Aware Token Stream (ablation row A5+).")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--overwrite", action="store_true",
                     help="Allow reusing an --out-dir that already has a log.csv. "
                          "Without this, a repeat run into the same directory fails "
                          "loudly instead of silently truncating the previous run's "
                          "log — that silent-overwrite behavior is exactly what "
                          "caused a real mismatch between a console-reported best "
                          "Dice and what the saved log actually contained. Default "
                          "to a fresh --out-dir per attempt instead of using this.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42,
                     help="Fixed for reproducibility across models/reruns — "
                          "keep this the same value across every ablation "
                          "row and baseline so differences in the results "
                          "table reflect the architecture, not init noise.")
    args = ap.parse_args()

    set_seed(args.seed)
    print(f"[train] seed={args.seed} (deterministic cudnn enabled)")

    out_dir = Path(args.out_dir)
    existing_log = out_dir / "log.csv"
    if existing_log.exists() and not args.overwrite:
        raise SystemExit(
            f"'{existing_log}' already exists. Reusing this --out-dir would "
            f"silently truncate a previous run's log the moment training "
            f"starts writing to it — use a fresh --out-dir for this attempt "
            f"(e.g. append _run2), or pass --overwrite if you're sure you "
            f"want to discard what's there."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = make_loaders(
        args.data_root, args.train_csv, args.val_csv,
        img_size=args.img_size, batch_size=args.batch_size,
        num_classes=args.num_classes, seed=args.seed,
    )

    model_kwargs = {}
    if args.model == "mscatnet":
        model_kwargs = dict(use_scl=args.use_scl, use_mscatf=args.use_mscatf,
                             use_mscatf_fine=args.use_mscatf_fine, use_bats=args.use_bats)
    model = get_model(args.model, num_classes=args.num_classes, img_size=args.img_size, **model_kwargs)
    model = model.to(args.device)

    n_params = count_params(model)
    gflops = count_flops(model, input_size=(1, 3, args.img_size, args.img_size))
    print(f"[train] model={args.model} params={n_params:.2f}M "
          f"gflops={'n/a' if gflops is None else f'{gflops:.2f}'}")

    ce = nn.CrossEntropyLoss()
    param_groups = get_param_groups(model, args.lr, args.backbone_lr_mult)
    optimizer = optim.AdamW(param_groups, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda epoch: warmup_cosine_lambda(epoch, args.warmup_epochs, args.epochs),
    )
    if args.warmup_epochs > 0 or args.backbone_lr_mult != 1.0:
        print(f"[train] warmup_epochs={args.warmup_epochs} backbone_lr_mult={args.backbone_lr_mult} "
              f"({len(param_groups)} param group{'s' if len(param_groups) > 1 else ''})")

    best_dice = -1.0
    log_path = out_dir / "log.csv"
    with open(log_path, "w") as f:
        f.write("epoch,train_loss,val_dice,val_iou,val_hd95,val_sens,val_spec,time_s\n")

    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()
        epoch_loss = 0.0
        for images, masks in train_loader:
            images, masks = images.to(args.device), masks.to(args.device)
            optimizer.zero_grad()
            logits = model(images)
            loss = args.ce_weight * ce(logits, masks) + (1 - args.ce_weight) * dice_loss(logits, masks)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()
        epoch_loss /= max(len(train_loader), 1)

        model.eval()
        all_results = []
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(args.device), masks.to(args.device)
                logits = model(images)
                all_results.extend(evaluate_batch(logits, masks))
        val_metrics = aggregate(all_results)

        dt = time.time() - t0
        print(f"[epoch {epoch+1}/{args.epochs}] loss={epoch_loss:.4f} "
              f"dice={val_metrics['dice']:.4f} iou={val_metrics['iou']:.4f} "
              f"hd95={val_metrics['hd95']:.2f} ({dt:.1f}s)")

        with open(log_path, "a") as f:
            f.write(f"{epoch+1},{epoch_loss:.4f},{val_metrics['dice']:.4f},"
                    f"{val_metrics['iou']:.4f},{val_metrics['hd95']:.2f},"
                    f"{val_metrics['sensitivity']:.4f},{val_metrics['specificity']:.4f},{dt:.1f}\n")

        if val_metrics["dice"] > best_dice:
            best_dice = val_metrics["dice"]
            torch.save(model.state_dict(), out_dir / "best.pt")
            print(f"  -> new best (dice={best_dice:.4f}), saved to {out_dir / 'best.pt'}")

    print(f"[train] done. best val dice={best_dice:.4f}. Log: {log_path}")


if __name__ == "__main__":
    main()
