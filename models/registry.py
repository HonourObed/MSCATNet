"""
Unified model factory for MSCATNet and external baselines.
"""
import sys
from pathlib import Path

import numpy as np
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parent.parent
EXTERNAL_DIR = ROOT_DIR / "external"
DEFAULT_VIT_CKPT = ROOT_DIR / "model" / "vit_checkpoint" / "imagenet21k" / "R50+ViT-B_16.npz"


def _build_transunet(
    num_classes: int,
    img_size: int,
    vit_name: str = "R50-ViT-B_16",
    n_skip: int = 3,
    vit_patches_size: int = 16,
    load_pretrained: bool = True,
):
    tu_path = str(EXTERNAL_DIR / "TransUNet")
    if tu_path not in sys.path:
        sys.path.insert(0, tu_path)
    from networks.vit_seg_modeling import VisionTransformer as ViT_seg
    from networks.vit_seg_modeling import CONFIGS as VIT_CONFIGS

    config_vit = VIT_CONFIGS[vit_name]
    config_vit.n_classes = num_classes
    config_vit.n_skip = n_skip
    if "R50" in vit_name:
        config_vit.patches.grid = (img_size // vit_patches_size, img_size // vit_patches_size)

    model = ViT_seg(config_vit, img_size=img_size, num_classes=num_classes)

    if load_pretrained:
        ckpt = DEFAULT_VIT_CKPT if DEFAULT_VIT_CKPT.exists() else Path(config_vit.pretrained_path)
        if ckpt.exists():
            model.load_from(weights=np.load(str(ckpt)))
            print(f"[registry] Loaded TransUNet pretrained weights from {ckpt}")
        else:
            print(f"[registry] WARNING: pretrained checkpoint not found at {ckpt} — using random init.")
    return model


def _build_uctransnet(num_classes: int, img_size: int, load_pretrained_unet: bool = False):
    uct_path = str(EXTERNAL_DIR / "UCTransNet")
    if uct_path not in sys.path:
        sys.path.insert(0, uct_path)
    from nets.UCTransNet import UCTransNet
    from Config import get_CTranS_config

    config = get_CTranS_config()
    return UCTransNet(config, n_channels=3, n_classes=num_classes, img_size=img_size)


def _build_mscatnet(num_classes: int, img_size: int, **kwargs):
    from models.mscatnet import MSCATNet
    return MSCATNet(num_classes=num_classes, img_size=img_size, **kwargs)


def get_model(name: str, num_classes: int = 2, img_size: int = 224, **kwargs) -> nn.Module:
    name = name.lower()
    if name == "transunet":
        return _build_transunet(num_classes, img_size, **kwargs)
    if name == "uctransnet":
        return _build_uctransnet(num_classes, img_size, **kwargs)
    if name == "mscatnet":
        return _build_mscatnet(num_classes, img_size, **kwargs)
    raise ValueError(f"Unknown model '{name}'. Expected one of: transunet, uctransnet, mscatnet.")
