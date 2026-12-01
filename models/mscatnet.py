"""
MSCATNet — built incrementally as the ablation ladder from the methodology
doc. This file is meant to grow in place, not be rewritten per row:

    Row A1 (done): dual encoder + naive fusion, no SCL, no MSCATF
    Row A2 (done): + Semantic Calibration Layer
    Row A3 (done): + MSCATF, coarse-token branch only
    Row A4 (done): + MSCATF, fine-token branch added (use_mscatf_fine=True)
    Row A5 (done): + Boundary-Aware Token Stream (use_bats=True)
    Full: same flags, all True — no separate flag needed, it's just A5

Each row is a flag on the same class (`use_scl`, `use_mscatf`, `use_bats`)
so `models/registry.py` and `train.py` never need to change as the model
grows — only this file does.

Backbone output formats were verified directly (not assumed) with timm
1.0.29 on 224x224 input:
    resnet34 (features_only):    NCHW, strides [4,8,16,32], channels [64,128,256,512]
    swin_tiny (features_only):   NHWC, strides [4,8,16,32], channels [96,192,384,768]
Swin's NHWC output is the easy silent-bug source here — this file permutes
it to NCHW immediately after the backbone call and nowhere else assumes a
format, so if you swap backbones later, that's the one place to check.
"""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DecoderBlock(nn.Module):
    """Upsample x2, concat with the matching-stage skip, two conv blocks."""

    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv1 = ConvBNReLU(in_ch + skip_ch, out_ch)
        self.conv2 = ConvBNReLU(out_ch, out_ch)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class LayerNorm2d(nn.Module):
    """LayerNorm over the channel dimension of an NCHW tensor (no learned
    affine here — SCL applies its own explicit gamma/beta afterward, kept
    separate so the calibration parameters are identifiable on their own
    rather than folded into a generic norm layer's weight/bias).
    """

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.num_channels = num_channels
        self.eps = eps

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, (self.num_channels,), eps=self.eps)
        return x.permute(0, 3, 1, 2)


class SemanticCalibrationLayer(nn.Module):
    """Methodology doc, Eq. (SCL): C_hat = gamma (*) LN(Conv1x1(C)) + beta.
    A 1x1 conv projects the CNN feature map to the fusion dimension, LN
    normalizes it, and an explicit learned per-channel scale/shift
    re-aligns its distribution toward what the ViT branch expects — before
    fusion sees it. This is the only difference between ablation rows A1
    and A2: everything downstream (fusion, decoder) is identical, so any
    Dice change between the two rows is attributable to this module.
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, out_ch, 1)
        self.norm = LayerNorm2d(out_ch)
        self.gamma = nn.Parameter(torch.ones(1, out_ch, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, out_ch, 1, 1))

    def forward(self, x):
        x = self.proj(x)
        x = self.norm(x)
        return self.gamma * x + self.beta


class TokenCrossAttention(nn.Module):
    """Generic token cross-attention: query tokens attend to key/value
    tokens from a possibly-different channel width. Wraps
    nn.MultiheadAttention — it already handles Q/K/V projections,
    multi-head split/merge, and scaled dot product correctly, so there's no
    reason to hand-roll attention math here and risk a subtle bug in it.
    Used both for MSCATF (ViT tokens as query) and BATS (boundary tokens
    as query) — same mechanism, different roles.
    """

    def __init__(self, query_dim: int, kv_dim: int, num_heads: int = 4):
        super().__init__()
        # 4 heads divides every width used here (96,192,384,768 for ViT
        # stages; 64 for the boundary stream) — nn.MultiheadAttention
        # requires embed_dim % num_heads == 0.
        self.attn = nn.MultiheadAttention(embed_dim=query_dim, num_heads=num_heads,
                                           kdim=kv_dim, vdim=kv_dim, batch_first=True)

    def forward(self, query_tokens, kv_tokens):
        out, _ = self.attn(query_tokens, kv_tokens, kv_tokens, need_weights=False)
        return out


class MSCATNet(nn.Module):
    def __init__(self, num_classes: int = 2, img_size: int = 224,
                 cnn_name: str = "resnet34",
                 vit_name: str = "swin_tiny_patch4_window7_224",
                 fusion_dim: int = 256, pretrained: bool = True,
                 use_scl: bool = False, use_mscatf: bool = False,
                 use_mscatf_fine: bool = False, use_bats: bool = False):
        super().__init__()
        if use_mscatf and not use_scl:
            raise ValueError(
                "MSCATF (A3/A4) builds on top of SCL (A2) in the ablation "
                "ladder — pass use_scl=True alongside use_mscatf=True."
            )
        if use_mscatf_fine and not use_mscatf:
            raise ValueError("use_mscatf_fine (row A4) requires use_mscatf=True (row A3) first.")
        if use_bats and not use_mscatf_fine:
            raise ValueError(
                "BATS (A5) builds on top of full MSCATF (A4) in the ablation "
                "ladder — pass use_mscatf=True and use_mscatf_fine=True "
                "alongside use_bats=True."
            )
        self.use_scl = use_scl
        self.use_mscatf = use_mscatf
        self.use_mscatf_fine = use_mscatf_fine
        self.use_bats = use_bats
        self.img_size = img_size

        if use_bats:
            self.bats_kv_pool_size = 14  # KV side pooled to a fixed small grid; see forward() for why

        self.cnn = timm.create_model(cnn_name, pretrained=pretrained, features_only=True,
                                      out_indices=(0, 1, 2, 3, 4) if use_bats else (1, 2, 3, 4))
        self.vit = timm.create_model(vit_name, pretrained=pretrained,
                                      features_only=True)

        all_cnn_channels = self.cnn.feature_info.channels()
        all_cnn_reduction = self.cnn.feature_info.reduction()
        if use_bats:
            # Index 0 is the stem (stride 2) — kept separate as the boundary
            # stream, verified directly against a live timm model before
            # writing this: 112x112, 64 channels for resnet34 at 224 input.
            boundary_channels = all_cnn_channels[0]
            cnn_channels = all_cnn_channels[1:]
            cnn_reduction = all_cnn_reduction[1:]
        else:
            cnn_channels = all_cnn_channels
            cnn_reduction = all_cnn_reduction
        vit_channels = self.vit.feature_info.channels()
        assert cnn_reduction == self.vit.feature_info.reduction(), (
            f"CNN and ViT branch strides must match for stage-wise fusion. "
            f"Got CNN={cnn_reduction} "
            f"ViT={self.vit.feature_info.reduction()}. If you swap backbones, "
            f"re-check this — it's exactly the kind of mismatch that fails "
            f"silently as a shape error deep in the decoder instead of here."
        )
        self.vit_channels = vit_channels

        # Row A1 (use_scl=False): plain 1x1 conv projection, no calibration.
        # Row A2+ (use_scl=True): SCL replaces it. This ModuleList is reused
        # as-is by MSCATF below — the coarse/fine tokens it attends over ARE
        # the calibrated features, so SCL's contribution stays isolated even
        # inside A3/A4's cross-attention fusion.
        if use_scl:
            self.cnn_proj = nn.ModuleList([SemanticCalibrationLayer(c, fusion_dim) for c in cnn_channels])
        else:
            self.cnn_proj = nn.ModuleList([nn.Conv2d(c, fusion_dim, 1) for c in cnn_channels])

        if use_mscatf:
            # Coarse tokens for stage i come from stage i+1's calibrated
            # features, 2x-pooled (per the methodology doc). The doc doesn't
            # address the last stage (no i+1 to borrow from) — my choice
            # here: fall back to the stage's own calibrated features,
            # pooled the same way, rather than skipping cross-attention at
            # that stage entirely. Flagging this as my adaptation, not
            # something the doc specifies.
            self.cross_attn = nn.ModuleList([
                TokenCrossAttention(query_dim=vc, kv_dim=fusion_dim, num_heads=4)
                for vc in vit_channels
            ])
            self.post_attn_proj = nn.ModuleList([nn.Conv2d(vc, fusion_dim, 1) for vc in vit_channels])
            if use_mscatf_fine:
                # Row A4: a second attention branch, query = ViT tokens at
                # stage i (same as coarse), KV = that SAME stage's own
                # calibrated features at FULL resolution (not pooled). This
                # is the expensive one: stage 0 is 3136 query tokens against
                # 3136 KV tokens. need_weights=False on both branches lets
                # PyTorch's SDPA backend use a memory-efficient/flash
                # attention kernel instead of materializing the full N×N
                # matrix — but FLOPs are still O(N^2), so this stage is
                # where slowness (not necessarily OOM) would show up first
                # if it's going to.
                self.cross_attn_fine = nn.ModuleList([
                    TokenCrossAttention(query_dim=vc, kv_dim=fusion_dim, num_heads=4)
                    for vc in vit_channels
                ])
        else:
            self.vit_proj = nn.ModuleList([nn.Conv2d(c, fusion_dim, 1) for c in vit_channels])
            self.fuse = nn.ModuleList([nn.Conv2d(2 * fusion_dim, fusion_dim, 1) for _ in cnn_channels])

        self.dec3 = DecoderBlock(fusion_dim, fusion_dim, fusion_dim)
        self.dec2 = DecoderBlock(fusion_dim, fusion_dim, fusion_dim)
        self.dec1 = DecoderBlock(fusion_dim, fusion_dim, fusion_dim)

        if use_bats:
            # Boundary tokens (query, kept at full stride-2 resolution —
            # 12544 positions at 224 input) attend to the decoder feature at
            # that same resolution, but the KV side is pooled down to a
            # fixed small grid first. Symmetric full-resolution attention
            # here would be a 12544x12544 matrix — bigger than even A4's
            # stage-0 fine attention (3136x3136) — so this asymmetry isn't
            # optional the way it was a convenience for MSCATF's coarse
            # branch; it's necessary to keep this tractable at all. Query
            # stays full-resolution so no boundary position is dropped;
            # only the context it draws from is summarized.
            self.bats_attn = TokenCrossAttention(query_dim=boundary_channels, kv_dim=fusion_dim, num_heads=4)
            self.bats_post_proj = nn.Conv2d(boundary_channels, fusion_dim, 1)
            self.bats_fuse = nn.Conv2d(2 * fusion_dim, fusion_dim, 1)

        self.final_up = nn.Sequential(
            ConvBNReLU(fusion_dim, fusion_dim // 2),
            ConvBNReLU(fusion_dim // 2, fusion_dim // 2),
        )
        self.head = nn.Conv2d(fusion_dim // 2, num_classes, 1)

    def _fuse_stage_naive(self, i, cnn_feat, vit_feat):
        c = self.cnn_proj[i](cnn_feat)
        v = self.vit_proj[i](vit_feat)
        return self.fuse[i](torch.cat([c, v], dim=1))

    def _fuse_stage_mscatf(self, i, calibrated_feats, vit_feat):
        """Row A3: ViT tokens at stage i attend to coarse (2x-pooled)
        calibrated CNN tokens from stage i+1. Row A4 (use_mscatf_fine=True)
        adds a second attention branch over that SAME stage's own
        calibrated features at full resolution — the detail A3 doesn't have
        access to, per the methodology doc's Eq. (mscatf-fuse):
        T~_i = T_i + Attn_fine(T_i, F_i) + Attn_coarse(T_i, G_i).
        """
        B, C, H, W = vit_feat.shape
        query = vit_feat.flatten(2).transpose(1, 2)  # [B, H*W, C]

        coarse_src = calibrated_feats[i + 1] if i < len(calibrated_feats) - 1 else calibrated_feats[i]
        coarse_map = F.avg_pool2d(coarse_src, kernel_size=2, stride=2)
        coarse_kv = coarse_map.flatten(2).transpose(1, 2)  # [B, Hc*Wc, fusion_dim]
        coarse_out = self.cross_attn[i](query, coarse_kv)   # [B, H*W, C]

        fused_tokens = query + coarse_out

        if self.use_mscatf_fine:
            fine_kv = calibrated_feats[i].flatten(2).transpose(1, 2)  # [B, H*W, fusion_dim], full res
            fine_out = self.cross_attn_fine[i](query, fine_kv)         # [B, H*W, C]
            fused_tokens = fused_tokens + fine_out

        fused_map = fused_tokens.transpose(1, 2).reshape(B, C, H, W)
        return self.post_attn_proj[i](fused_map)       # -> fusion_dim, matches decoder's expected width

    def _apply_bats(self, decoder_feat, boundary_feat):
        """Per the methodology doc's BATS equation:
        B_hat = softmax((B W_Q)(T~ W_K)^T / sqrt(d_k)) (T~ W_V)
        with B (boundary tokens) as query and the decoder feature as K/V.
        B_hat is then concatenated with the decoder feature before further
        upsampling. Query stays at boundary_feat's native resolution; KV is
        pooled down first (see the module construction comment for why).
        """
        Bn, C, H, W = decoder_feat.shape
        target_h, target_w = boundary_feat.shape[-2:]
        decoder_up = F.interpolate(decoder_feat, size=(target_h, target_w),
                                    mode="bilinear", align_corners=False)

        query = boundary_feat.flatten(2).transpose(1, 2)  # [B, Hb*Wb, boundary_channels]
        kv_map = F.adaptive_avg_pool2d(decoder_up, self.bats_kv_pool_size)
        kv = kv_map.flatten(2).transpose(1, 2)             # [B, k*k, fusion_dim]

        b_hat = self.bats_attn(query, kv)                   # [B, Hb*Wb, boundary_channels]
        b_hat_map = b_hat.transpose(1, 2).reshape(Bn, -1, target_h, target_w)
        b_hat_map = self.bats_post_proj(b_hat_map)           # -> fusion_dim

        fused = torch.cat([b_hat_map, decoder_up], dim=1)    # [B, 2*fusion_dim, Hb, Wb]
        return self.bats_fuse(fused)                          # -> fusion_dim

    def forward(self, x):
        cnn_feats_all = self.cnn(x)
        if self.use_bats:
            boundary_feat, cnn_feats = cnn_feats_all[0], cnn_feats_all[1:]
        else:
            boundary_feat, cnn_feats = None, cnn_feats_all
        vit_feats = self.vit(x)                       # list of 4, NHWC (timm swin convention)
        vit_feats = [f.permute(0, 3, 1, 2).contiguous() for f in vit_feats]  # -> NCHW

        if self.use_mscatf:
            calibrated = [self.cnn_proj[i](cnn_feats[i]) for i in range(4)]
            fused = [self._fuse_stage_mscatf(i, calibrated, vit_feats[i]) for i in range(4)]
        else:
            fused = [self._fuse_stage_naive(i, cnn_feats[i], vit_feats[i]) for i in range(4)]
        f0, f1, f2, f3 = fused  # strides 4, 8, 16, 32

        d = self.dec3(f3, f2)
        d = self.dec2(d, f1)
        d = self.dec1(d, f0)   # stride 4 (56x56 at 224 input)

        if self.use_bats:
            d = self._apply_bats(d, boundary_feat)  # -> stride 2 (112x112), fusion_dim

        d = F.interpolate(d, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        d = self.final_up(d)
        return self.head(d)


if __name__ == "__main__":
    # Structural sanity check — run this file directly (CPU, pretrained=False
    # so it needs no network) to confirm every implemented row still
    # produces the right output shape before wiring into the registry or
    # launching a real run.
    x = torch.randn(2, 3, 224, 224)
    configs = [
        dict(use_scl=False, use_mscatf=False),
        dict(use_scl=True, use_mscatf=False),
        dict(use_scl=True, use_mscatf=True),
        dict(use_scl=True, use_mscatf=True, use_mscatf_fine=True),
        dict(use_scl=True, use_mscatf=True, use_mscatf_fine=True, use_bats=True),
    ]
    for cfg in configs:
        model = MSCATNet(num_classes=2, img_size=224, pretrained=False, **cfg)
        out = model(x)
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"{cfg}: output shape {tuple(out.shape)} "
              f"(expect (2, 2, 224, 224)), params {n_params:.2f}M")
