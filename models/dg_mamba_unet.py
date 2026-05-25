from __future__ import annotations

import torch
import torch.nn as nn

from models.gates import DynamicGate
from models.mamba_block import MultiScanMambaStage
from models.unet import ConvBlock, DownBlock, UpBlock


class DG_MambaUNet(nn.Module):
    """
    DG-MambaUNet: Multi-direction scanning Mamba + Dynamic Gated skip connections.

    Combines both innovations:
    1. MultiScanMambaStage (4-direction scanning fusion)
    2. DynamicGate on each skip connection (channel + spatial adaptive gating)
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 4,
        base_channels: int = 32,
        mamba_d_state: int = 16,
        mamba_d_conv: int = 4,
        mamba_expand: int = 2,
    ):
        super().__init__()
        c1, c2, c3, c4, c5 = (
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
            base_channels * 16,
        )

        self.enc1 = ConvBlock(in_channels, c1)
        self.enc2 = DownBlock(c1, c2)
        self.enc3 = DownBlock(c2, c3)
        self.enc4 = MultiScanMambaStage(
            c3, c4,
            d_state=mamba_d_state, d_conv=mamba_d_conv, expand=mamba_expand,
            downsample=True,
        )
        self.bottleneck = MultiScanMambaStage(
            c4, c5,
            d_state=mamba_d_state, d_conv=mamba_d_conv, expand=mamba_expand,
            downsample=True,
        )

        # Dynamic gates at each skip connection level
        self.gate1 = DynamicGate(c1)
        self.gate2 = DynamicGate(c2)
        self.gate3 = DynamicGate(c3)
        self.gate4 = DynamicGate(c4)

        self.dec4 = UpBlock(c5, c4, c4)
        self.dec3 = UpBlock(c4, c3, c3)
        self.dec2 = UpBlock(c3, c2, c2)
        self.dec1 = UpBlock(c2, c1, c1)
        self.head = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder (no gate here)
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        b = self.bottleneck(e4)

        # Decoder with gated skip connections
        # Gate applied to skip features before passing to decoder
        d4 = self.dec4(b, self.gate4(e4))
        d3 = self.dec3(d4, self.gate3(e3))
        d2 = self.dec2(d3, self.gate2(e2))
        d1 = self.dec1(d2, self.gate1(e1))
        return self.head(d1)
