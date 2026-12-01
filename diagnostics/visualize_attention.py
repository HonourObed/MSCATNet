"""
Mechanistic diagnostics for MSCATNet (A5):
1. Semantic Calibration Layer (SCL): measures channel-averaged spatial cosine
   similarity between CNN stage-3 features and raw Swin stage-3 tokens before
   and after calibration across validation images.
2. Boundary-Aware Token Stream (BATS): extracts per-query peak attention weights
   at stride-2 resolution (112x112) and compares against a uniform baseline.
"""
import argparse
import sys
import types
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.registry import get_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="Path to trained A5 best.pt checkpoint")
    ap.add_argument("--data-root", required=True, help="Root directory containing images/")
    ap.add_argument("--val-csv", required=True, help="Validation CSV with 'image' column")
    ap.add_argument("--num-classes", type=int, default=2)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--num-images", type=int, default=8)
    ap.add_argument("--out-fig", default="assets/diagnostic_results_v2.png")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = get_model(
        "mscatnet",
        num_classes=args.num_classes,
        img_size=args.img_size,
        use_scl=True,
        use_mscatf=True,
        use_mscatf_fine=True,
        use_bats=True,
    ).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device), strict=False)
    model.eval()

    activations = {}

    def get_activation(name):
        def hook(_module, _inp, output):
            activations[name] = output.detach()
        return hook

    model.cnn_proj[3].proj.register_forward_hook(get_activation("cnn_raw_stage3"))
    model.cnn_proj[3].register_forward_hook(get_activation("cnn_calibrated_stage3"))

    def bats_forward_with_weights(self, query_tokens, kv_tokens):
        out, weights = self.attn(query_tokens, kv_tokens, kv_tokens, need_weights=True)
        activations["bats_attn_weights"] = weights.detach()
        return out

    model.bats_attn.forward = types.MethodType(bats_forward_with_weights, model.bats_attn)

    val_df = pd.read_csv(args.val_csv)
    data_root = Path(args.data_root)
    n_images = min(args.num_images, len(val_df))
    sims_before, sims_after = [], []
    cos = torch.nn.CosineSimilarity(dim=1)

    last_img = None
    for idx in range(n_images):
        img_path = data_root / val_df.iloc[idx]["image"]
        img = Image.open(img_path).convert("RGB")
        last_img = img
        img_t = TF.resize(img, [args.img_size, args.img_size])
        img_t = TF.to_tensor(img_t)
        img_t = TF.normalize(img_t, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        input_tensor = img_t.unsqueeze(0).to(device)

        with torch.no_grad():
            vit_feats_raw = model.vit(input_tensor)
            vit_raw_stage3 = vit_feats_raw[3].permute(0, 3, 1, 2).contiguous()
            _ = model(input_tensor)

        raw_cnn_pooled = activations["cnn_raw_stage3"].flatten(2).mean(dim=1)
        cal_cnn_pooled = activations["cnn_calibrated_stage3"].flatten(2).mean(dim=1)
        vit_pooled = vit_raw_stage3.flatten(2).mean(dim=1)

        sims_before.append(cos(raw_cnn_pooled, vit_pooled).item())
        sims_after.append(cos(cal_cnn_pooled, vit_pooled).item())

    sims_before, sims_after = np.array(sims_before), np.array(sims_after)
    diff = sims_after.mean() - sims_before.mean()
    pooled_std = np.sqrt((sims_before.std() ** 2 + sims_after.std() ** 2) / 2)

    print(f"BEFORE SCL: mean={sims_before.mean():.4f} std={sims_before.std():.4f} (n={n_images})")
    print(f"AFTER  SCL: mean={sims_after.mean():.4f} std={sims_after.std():.4f} (n={n_images})")
    print(f"Difference: {diff:+.4f} (pooled per-image std ~{pooled_std:.4f})")

    weights = activations["bats_attn_weights"][0]  # [12544, 196]
    side = args.img_size // 2
    peak_map = weights.max(dim=1).values.reshape(side, side).cpu().numpy()
    uniform_baseline = 1.0 / weights.shape[1]
    print(f"\nBATS peak attention: mean={peak_map.mean():.4f}, uniform baseline={uniform_baseline:.4f}")

    out_path = Path(args.out_fig)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title("Original Image")
    plt.imshow(last_img.resize((args.img_size, args.img_size)))
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title("BATS Peak Attention")
    plt.imshow(peak_map, cmap="jet")
    plt.colorbar()
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    print(f"Saved diagnostic visualization to {out_path}")


if __name__ == "__main__":
    main()
