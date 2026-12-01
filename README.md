# MSCATNet: Multi-Scale Cross-Attention & Boundary-Aware Fusion for Medical Image Segmentation

MSCATNet is a dual-encoder CNN–Transformer segmentation architecture built to investigate a specific architectural question:

> *Do explicit feature calibration, multi-scale cross-attention fusion, and a high-resolution boundary token stream improve fine-grained medical image segmentation—and on what kinds of tasks?*

Rather than assuming hybrid fusion helps uniformly, this repository implements a controlled, cumulative ablation ladder (**A1–A5**) alongside external baselines (**TransUNet**, **UCTransNet**) under a single unified training and evaluation pipeline across four biomedical segmentation benchmarks.

---

## Architecture Overview

MSCATNet runs a **ResNet-34** encoder and a **Swin-Tiny** encoder (both ImageNet-1k pretrained via `timm`) in parallel at strides `[4, 8, 16, 32]`, fusing features stage by stage into a 256-channel U-Net-style decoder.

Three modular components are evaluated cumulatively via CLI flags:

1. **Semantic Calibration Layer (`--use-scl`)**: Projects CNN feature maps via a $1\times 1$ convolution, applies channel-wise LayerNorm, and re-aligns feature distributions with learned per-channel scale ($\gamma$) and shift ($\beta$) parameters before fusion.
2. **Multi-Scale Cross-Attention Fusion (`--use-mscatf`, `--use-mscatf-fine`)**: Uses Swin tokens as queries in two residual cross-attention branches over calibrated CNN features:
   - *Coarse branch*: attends to $2\times$-pooled calibrated CNN tokens from stage $i+1$ (the deepest stage falls back to its own pooled calibrated features).
   - *Fine branch*: attends to full-resolution calibrated CNN tokens from the same stage $i$.
3. **Boundary-Aware Token Stream (`--use-bats`)**: Retains the ResNet-34 stride-2 stem ($112\times 112$, $12{,}544$ positions) as full-resolution boundary queries attending to decoder features adaptively pooled to a $14\times 14$ ($196$-token) key/value grid, then concatenates and fuses before final upsampling.

### Cumulative Ablation Ladder

| Row | Configuration | Flags | Params (M) | Notes |
| :--- | :--- | :--- | :---: | :--- |
| **A1** | Dual encoder + naive concat fusion | *(none)* | 55.70 | Concat + $1\times 1$ conv baseline |
| **A2** | + Semantic Calibration Layer | `--use-scl` | 55.70 | Replaces plain $1\times 1$ CNN projection |
| **A3** | + MSCATF (coarse branch) | `--use-scl --use-mscatf` | 57.49 | $\le 196$ coarse KV tokens per stage |
| **A4** | + MSCATF (fine branch) | `--use-scl --use-mscatf --use-mscatf-fine` | 59.80 | Full-res stage-0 attention ($3136\times 3136$) |
| **A5** | + Boundary-Aware Token Stream (Full) | `--use-scl --use-mscatf --use-mscatf-fine --use-bats` | 59.98 | $12{,}544$ boundary queries, $196$ pooled keys |

---

## Experimental Protocol

All models share the same training loop (`train.py`):
- **Input resolution**: $224\times 224$
- **Optimizer & schedule**: AdamW ($\text{lr}=10^{-4}$, $\text{weight decay}=10^{-4}$), cosine decay, 100 epochs, batch size 8 (MSCATNet uses 5-epoch linear warmup with `0.1x` backbone LR multiplier)
- **Loss**: $0.5\,\mathcal{L}_{\text{CE}} + 0.5\,\mathcal{L}_{\text{Dice}}$
- **Reproducibility**: Fixed seed `42` with deterministic cuDNN; `--overwrite` guard prevents silent log truncation
- **Baselines**: TransUNet (`R50-ViT-B_16`, ImageNet-21k pretrained) and UCTransNet (trained from scratch under the shared recipe)

| Dataset | Domain | Classes | Split Strategy |
| :--- | :--- | :---: | :--- |
| **MP-IDB** | Malaria parasites (thin blood smears) | 2 | Random 70 / 15 / 15 (148 train) |
| **DRIVE** | Retinal blood vessels | 2 | 16 train / 4 val (from 20 official train) |
| **ISIC 2018 (Task 1)** | Skin lesions | 2 | Random 70 / 15 / 15 (1,816 train) |
| **ACDC** | Cardiac MRI (RV, Myo, LV) | 4 | Patient-level 70 / 10 / 20 (2D slices) |

---

## Findings to Date

> **Note on evaluation status:** All Dice values below are **best-epoch validation Dice** recorded from training logs. Held-out test-set evaluation of saved checkpoints is pending and is the next step before making generalization claims.

### Cross-Dataset Summary (Peak Validation Dice)

| Dataset | A1 (Naive) | A5 (Full) | $\Delta$ (A5 − A1) | Key Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **MP-IDB** | **0.8132** | 0.7794 | -0.034 | Naive fusion leads; ~2–3 pt run-to-run noise |
| **DRIVE** | 0.6518 | **0.7186** | **+0.067** | Full model leads; reproduced within <0.3 pt on rerun |
| **ISIC 2018** | 0.9025 | 0.9007 | -0.002 | All pretrained models tied within 0.36 pts |
| **ACDC** | 0.9811 | 0.9811 | 0.000 | Currently uninterpretable (see note below) |

### Detailed Validation Results

<details>
<summary><strong>MP-IDB (Malaria Parasites)</strong></summary>

| Model | Peak Val Dice | Notes |
| :--- | :---: | :--- |
| TransUNet | **0.8446** | ImageNet-21k pretrained; epoch 73 |
| A1 (Naive) | 0.8132 | Best MSCATNet row; peaks at epoch 37 then drifts (~0.79) |
| A4 (+MSCATF fine) | 0.8031 | Tighter late-training HD95 (~15–25 px vs A1 ~25 px) |
| A2 (+SCL) | 0.78–0.80 | ~2–3 pt variance across same-seed GPU runs |
| UCTransNet | 0.7819 | Trained from scratch |
| A5 (Full) | 0.7794 | Rerun: 0.7759 |
| A3 (+MSCATF coarse) | 0.7657 | Reproducible across reruns (~0.76–0.77) |

</details>

<details>
<summary><strong>DRIVE (Retinal Vessels)</strong></summary>

| Model | Peak Val Dice | Late-Training HD95 (px) |
| :--- | :---: | :---: |
| **A5 (Full)** | **0.7186** *(rerun: 0.7165)* | **6.1** |
| A2 (+SCL) | 0.6787 | 7.6 |
| A4 (+MSCATF fine) | 0.6679 | 7.9 |
| A3 (+MSCATF coarse) | 0.6629 | 8.2 |
| TransUNet | 0.6529 | 6.8 |
| A1 (Naive) | 0.6518 *(rerun: 0.6520)* | 8.1 |
| UCTransNet | 0.6310 | 10.2 |

</details>

<details>
<summary><strong>ISIC 2018 (Skin Lesions)</strong></summary>

| Model | Peak Val Dice | Late-Training HD95 (px) |
| :--- | :---: | :---: |
| A3 (+MSCATF coarse) | 0.9043 | 9.8 |
| A2 (+SCL) | 0.9041 | 9.9 |
| TransUNet | 0.9031 | 10.4 |
| A4 (+MSCATF fine) | 0.9029 | 9.9 |
| A1 (Naive) | 0.9025 | 10.0 |
| A5 (Full) | 0.9007 | 10.3 |
| UCTransNet | 0.8941 | 11.6 |

</details>

**ACDC Audit Note:** All seven models converge to `0.9779–0.9815` validation Dice with an identical final training loss (`~0.256`), whereas published 3D-volume ACDC means lie around `0.88–0.92`. This pattern is consistent with empty foreground classes on 2D slices being scored as `1.0` in class-averaged Dice and creating a `0.25` Dice-loss floor. ACDC is excluded from architectural conclusions pending mask-label auditing and 3D per-volume evaluation.

---

## Mechanistic Diagnostics

To verify that null results on MP-IDB and ISIC are not caused by broken modules, `diagnostics/visualize_attention.py` probes the trained A5 model directly:

- **SCL alignment**: Channel-averaged spatial cosine similarity between stage-3 CNN features and raw Swin stage-3 tokens rises from **$-0.358 \pm 0.118$** before calibration to **$+0.856 \pm 0.037$** after calibration ($n=8$ images).
- **BATS selectivity**: Mean peak boundary attention reaches **$0.246$** against a uniform baseline of **$0.0051$** ($\approx 48\times$), with spatial focus aligning along cell outlines and stained structures.

---

## Quick Start

### 1. Environment & Baselines
```bash
pip install -r requirements.txt
bash scripts/setup_baselines.sh
```

Verify the MSCATNet architecture across all five ablation rows on CPU:
```bash
python models/mscatnet.py
```

### 2. Prepare a Dataset
```bash
# Example: DRIVE
python scripts/prepare_drive.py --raw-root /path/to/DRIVE --out-root ./data/drive

# Example: ISIC 2018 (fast-symlinked)
python scripts/prepare_isic.py --raw-root /path/to/ISIC2018 --out-root ./data/isic

# Example: ACDC (supports .nii and .nii.gz, patient-level split)
python scripts/prepare_acdc.py --raw-root /path/to/ACDC/training --out-root ./data/acdc
```

### 3. Train
```bash
# Full MSCATNet (A5) on DRIVE
python train.py --model mscatnet \
    --data-root ./data/drive \
    --train-csv ./data/drive/train.csv \
    --val-csv ./data/drive/val.csv \
    --epochs 100 --batch-size 8 --img-size 224 \
    --warmup-epochs 5 --backbone-lr-mult 0.1 \
    --use-scl --use-mscatf --use-mscatf-fine --use-bats \
    --out-dir ./runs/mscatnet_drive_a5 \
    --seed 42

# TransUNet baseline on DRIVE
python train.py --model transunet \
    --data-root ./data/drive \
    --train-csv ./data/drive/train.csv \
    --val-csv ./data/drive/val.csv \
    --epochs 100 --batch-size 8 --img-size 224 \
    --out-dir ./runs/transunet_drive \
    --seed 42
```

For ACDC, add `--num-classes 4`.

### 4. Diagnostics & Result Tabulation
```bash
python diagnostics/visualize_attention.py \
    --checkpoint ./runs/mscatnet_a5/best.pt \
    --data-root ./data/mpidb \
    --val-csv ./data/mpidb/val.csv

python scripts/tabulate_results.py --runs-dir ./runs
```

---

## Open Work & Roadmap

- [ ] **Held-out test evaluation**: Implement `evaluate.py` to score all saved `best.pt` checkpoints on held-out test splits.
- [ ] **ACDC resolution**: Audit pixel counts per class in prepared masks and add 3D per-volume Dice/HD95 reconstruction.
- [ ] **Swin-UNet baseline**: Complete runs on MP-IDB, DRIVE, and ISIC to isolate the contribution of the CNN branch.
- [ ] **Thin-structure replication**: Replicate the DRIVE A1 vs. A5 gap across multiple seeds and a second vessel dataset (STARE / CHASE_DB1).
- [ ] **Diagnostic controls**: Add a random-initialization control for BATS peak attention maps.
