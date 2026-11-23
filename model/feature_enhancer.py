"""Spatially adaptive fusion for density features ordered high to low resolution."""

import torch
from torch import nn
from torch.nn import functional as F


def _resolve_group_norm_groups(channels, preferred_groups):
    groups = min(preferred_groups, channels)
    while groups > 1 and channels % groups != 0:
        groups -= 1
    return groups

class ResidualBlock(nn.Module):
    def __init__(self, channels, gn_groups=32, reduction=16):
        super().__init__()
        groups = _resolve_group_norm_groups(channels, gn_groups)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.gn1 = nn.GroupNorm(groups, channels)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.gn2 = nn.GroupNorm(groups, channels)

        self.spatial = nn.Conv2d(2, 1, 7, padding=3)                     # 算子2
        hidden = max(channels // reduction, 8)
        self.se = nn.Sequential(                                        # 算子1
            nn.Conv2d(channels, hidden, 1), nn.GELU(),
            nn.Conv2d(hidden, channels, 1),
        )

    def forward(self, x):
        residual = x
        out = self.act(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))

        # spatial attention
        avg = out.mean(1, keepdim=True)
        mx  = out.max(1, keepdim=True)[0]
        out = out * self.spatial(torch.cat([mx, avg], 1)).sigmoid()

        # channel attention
        a = self.se(F.adaptive_avg_pool2d(out, 1) + F.adaptive_max_pool2d(out, 1)).sigmoid()
        out = out * a

        return self.act(out + residual)


class AdaptivelyScaleFeatureEnhancer(nn.Module):
    """Enhance three BCHW features while preserving their shapes and ordering.

    Fusion runs at the middle resolution. Compared with the previous version,
    the 64-channel bottleneck and the depthwise context branches are replaced by
    full-channel ``ResidualBlock`` modules (Conv3x3 + GroupNorm + GELU
    with a residual connection). A residual path with small
    learned scales still preserves the density branch's initialization.
    """

    def __init__(self, channels=256, num_blocks=3, gn_groups=32):
        super().__init__()
        if channels < 1 or num_blocks < 1:
            raise ValueError("Channel counts must be positive")
        self.channels = channels

        self.refine = nn.ModuleList([
            ResidualBlock(channels=channels, gn_groups=gn_groups) for _ in range(num_blocks)
        ])

        self.scale_selector = nn.Conv2d(channels * 3, 3, 1)

        self.outputs = nn.ModuleList([
            ResidualBlock(channels=channels, gn_groups=gn_groups) for _ in range(num_blocks)
        ])

        nn.init.zeros_(self.scale_selector.weight)
        nn.init.zeros_(self.scale_selector.bias)

    @staticmethod
    def _resize(x, size):
        if x.shape[-2:] == size:
            return x
        if all(a >= b for a, b in zip(x.shape[-2:], size)):
            return F.adaptive_avg_pool2d(x, size)
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)

    def forward(self, features):
        if len(features) != 3:
            raise ValueError("Expected three features ordered high to low resolution")
        for x in features:
            if x.ndim != 4 or x.shape[1] != self.channels:
                raise ValueError(f"Expected BCHW features with {self.channels} channels")
        if any(x.shape[0] != features[0].shape[0] for x in features):
            raise ValueError("Feature batch sizes must match")
        if any(a < b for fine, coarse in zip(features, features[1:])
               for a, b in zip(fine.shape[-2:], coarse.shape[-2:])):
            raise ValueError("Features must be ordered high to low resolution")

        # Per-scale full-channel refinement.
        refined = [re(x) for _, (x,re) in enumerate(zip(features, self.refine))]

        # Fuse the refined scales at the middle resolution.
        size = features[1].shape[-2:]
        aligned = [self._resize(x, size) for x in refined]
        weights = self.scale_selector(torch.cat(aligned, dim=1)).softmax(dim=1)

        fused = [weights[:, i:i + 1] * x for i, x in enumerate(aligned)]

        return [
            proj(self._resize(fuse, x.shape[-2:]))
            for i,(fuse, x, proj) in enumerate(zip(fused, refined, self.outputs))
        ]

        