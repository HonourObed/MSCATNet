#!/usr/bin/env bash
set -euo pipefail

mkdir -p external model/vit_checkpoint/imagenet21k

if [ ! -d "external/TransUNet" ]; then
    git clone https://github.com/Beckschen/TransUNet.git external/TransUNet
fi

if [ ! -d "external/UCTransNet" ]; then
    git clone https://github.com/McGregorWwww/UCTransNet.git external/UCTransNet
fi

CKPT="model/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz"
if [ ! -f "$CKPT" ]; then
    wget https://storage.googleapis.com/vit_models/imagenet21k/R50+ViT-B_16.npz -O "$CKPT"
fi

echo "[setup] External baselines and TransUNet pretrained weights are ready."
