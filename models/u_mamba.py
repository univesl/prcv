"""
U-Mamba: Mamba for Universal Image Segmentation
Reference: Li et al., "U-Mamba: Mamba for Universal Image Segmentation", arXiv 2024

This model replaces the entire UNet encoder with Mamba blocks,
keeping the decoder and skip connections unchanged.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.mamba_block import MambaStage
from models.unet import UpBlock


class UMamba(nn.Module):
    """
    U-Mamba: Replace entire UNet encoder with Mamba blocks.
    
    Architecture:
    - Encoder: 4 stages of Mamba blocks (with downsampling)
    - Bottleneck: Mamba blocks
    - Decoder: Standard UNet decoder with transposed convolutions
    - Skip: Direct concatenation (standard UNet skip)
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

        # Initial projection (1x1 conv to first channel size)
        self.input_proj = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
        )

        # Encoder: All Mamba stages (no CNN)
        # Stage 1: No downsampling for first stage after input_proj
        self.enc1 = MambaStage(
            c1, c1,
            d_state=mamba_d_state,
            d_conv=mamba_d_conv,
            expand=mamba_expand,
            downsample=False,
        )
        
        self.enc2 = MambaStage(
            c1, c2,
            d_state=mamba_d_state,
            d_conv=mamba_d_conv,
            expand=mamba_expand,
            downsample=True,
        )
        
        self.enc3 = MambaStage(
            c2, c3,
            d_state=mamba_d_state,
            d_conv=mamba_d_conv,
            expand=mamba_expand,
            downsample=True,
        )
        
        self.enc4 = MambaStage(
            c3, c4,
            d_state=mamba_d_state,
            d_conv=mamba_d_conv,
            expand=mamba_expand,
            downsample=True,
        )

        # Bottleneck
        self.bottleneck = MambaStage(
            c4, c5,
            d_state=mamba_d_state,
            d_conv=mamba_d_conv,
            expand=mamba_expand,
            downsample=True,
        )

        # Decoder: Standard UNet decoder
        self.up4 = UpBlock(c5, c4, c4)
        self.up3 = UpBlock(c4, c3, c3)
        self.up2 = UpBlock(c3, c2, c2)
        self.up1 = UpBlock(c2, c1, c1)

        # Final segmentation head
        self.seg_head = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input projection
        x = self.input_proj(x)

        # Encoder with skip connections
        e1 = self.enc1(x)   # [B, c1, H, W]
        e2 = self.enc2(e1)  # [B, c2, H/2, W/2]
        e3 = self.enc3(e2)  # [B, c3, H/4, W/4]
        e4 = self.enc4(e3)  # [B, c4, H/8, W/8]

        # Bottleneck
        b = self.bottleneck(e4)  # [B, c5, H/16, W/16]

        # Decoder with skip connections (standard concatenation)
        d4 = self.up4(b, e4)   # [B, c4, H/8, W/8]
        d3 = self.up3(d4, e3)  # [B, c3, H/4, W/4]
        d2 = self.up2(d3, e2)  # [B, c2, H/2, W/2]
        d1 = self.up1(d2, e1)  # [B, c1, H, W]

        # Output
        return self.seg_head(d1)
