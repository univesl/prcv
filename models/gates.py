from __future__ import annotations

import torch
import torch.nn as nn


class DynamicGate(nn.Module):
    """
    Channel-wise + spatial-wise dynamic gating for skip connections.

    Generates a data-dependent gate map from the skip feature,
    then applies it element-wise before passing to the decoder.

    Input/Output shape: [B, C, H, W]
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        # Channel gate: GAP → FC → ReLU → FC → Sigmoid
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, max(channels // reduction, 4), kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(channels // reduction, 4), channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        # Spatial gate: Conv2d(1, 1) → Sigmoid
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, skip: torch.Tensor) -> torch.Tensor:
        # Channel gate: [B, C, 1, 1]
        c_gate = self.channel_gate(skip)
        # Spatial gate: [B, 1, H, W]
        s_gate = self.spatial_gate(skip)
        # Combined gate
        gate = c_gate * s_gate
        return skip * gate
