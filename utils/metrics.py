"""
Evaluation metrics for MSCATNet and baselines.
Verified against synthetic masks — see the sanity check at the bottom of this
file (run `python metrics.py` directly to re-check on your machine).

All functions operate on a single 2D binary (or per-class) mask pair.
For batched multi-class tensors, use the `*_batch` wrappers.
"""
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, binary_erosion


# ------------------------------------------------------------------ #
# Single-mask metrics (numpy, 2D boolean arrays)
# ------------------------------------------------------------------ #

def dice_score(pred: np.ndarray, target: np.ndarray, eps: float = 1e-6) -> float:
    pred, target = pred.astype(bool), target.astype(bool)
    inter = np.logical_and(pred, target).sum()
    return (2 * inter + eps) / (pred.sum() + target.sum() + eps)


def iou_score(pred: np.ndarray, target: np.ndarray, eps: float = 1e-6) -> float:
    pred, target = pred.astype(bool), target.astype(bool)
    inter = np.logical_and(pred, target).sum()
    union = np.logical_or(pred, target).sum()
    return (inter + eps) / (union + eps)


def hd95(pred: np.ndarray, target: np.ndarray) -> float:
    """95th-percentile Hausdorff distance between mask boundaries (in pixels).
    Returns np.nan if either mask is empty (undefined) — filter these out
    before averaging, don't treat nan as 0.
    """
    pred, target = pred.astype(bool), target.astype(bool)
    if pred.sum() == 0 or target.sum() == 0:
        return float("nan")
    pred_b = pred ^ binary_erosion(pred)
    targ_b = target ^ binary_erosion(target)
    dt_targ = distance_transform_edt(~targ_b)
    dt_pred = distance_transform_edt(~pred_b)
    d_pred_to_targ = dt_targ[pred_b]
    d_targ_to_pred = dt_pred[targ_b]
    return float(np.percentile(np.hstack([d_pred_to_targ, d_targ_to_pred]), 95))


def sensitivity_specificity(pred: np.ndarray, target: np.ndarray, eps: float = 1e-6):
    pred, target = pred.astype(bool), target.astype(bool)
    tp = np.logical_and(pred, target).sum()
    fn = np.logical_and(~pred, target).sum()
    tn = np.logical_and(~pred, ~target).sum()
    fp = np.logical_and(pred, ~target).sum()
    sens = (tp + eps) / (tp + fn + eps)
    spec = (tn + eps) / (tn + fp + eps)
    return float(sens), float(spec)


# ------------------------------------------------------------------ #
# Batched wrappers for torch tensors during training/eval loops
# logits: [B, C, H, W] raw model output; target: [B, H, W] class indices
# ------------------------------------------------------------------ #

def evaluate_batch(logits: torch.Tensor, target: torch.Tensor, fg_class: int = 1):
    """Returns per-sample dict of dice/iou/hd95/sens/spec for the foreground
    class. Aggregate these across the val set with nan-aware averaging
    (np.nanmean) since hd95 is undefined for empty masks.
    """
    preds = torch.argmax(logits, dim=1).cpu().numpy()
    targets = target.cpu().numpy()
    results = []
    for p, t in zip(preds, targets):
        p_fg, t_fg = (p == fg_class), (t == fg_class)
        sens, spec = sensitivity_specificity(p_fg, t_fg)
        results.append({
            "dice": dice_score(p_fg, t_fg),
            "iou": iou_score(p_fg, t_fg),
            "hd95": hd95(p_fg, t_fg),
            "sensitivity": sens,
            "specificity": spec,
        })
    return results


def aggregate(results: list) -> dict:
    keys = results[0].keys()
    return {k: float(np.nanmean([r[k] for r in results])) for k in keys}


# ------------------------------------------------------------------ #
# Efficiency metrics
# ------------------------------------------------------------------ #

def count_params(model: torch.nn.Module) -> float:
    """Returns trainable parameter count in millions."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6


def count_flops(model: torch.nn.Module, input_size=(1, 3, 224, 224)) -> float:
    """Returns GFLOPs for one forward pass. Requires `thop`
    (`pip install thop --break-system-packages`). Falls back to None with a
    warning if thop isn't installed — don't block on this, params + a manual
    note that FLOPs are pending is fine for early drafts.
    """
    try:
        from thop import profile
    except ImportError:
        print("[metrics] thop not installed — skipping FLOPs. "
              "pip install thop --break-system-packages")
        return None
    dummy = torch.randn(*input_size)
    macs, _ = profile(model, inputs=(dummy,), verbose=False)
    return macs * 2 / 1e9  # MACs -> FLOPs, then to G


if __name__ == "__main__":
    # Sanity check — run this file directly to re-verify on your machine.
    p = np.zeros((100, 100)); p[30:70, 30:70] = 1
    t = np.zeros((100, 100)); t[32:68, 32:68] = 1
    print("dice (should be ~0.895):", dice_score(p, t))
    print("hd95 (should be 2.0px):", hd95(p, t))
    print("identical dice (should be 1.0):", dice_score(p, p))
    print("identical hd95 (should be 0.0):", hd95(p, p))
