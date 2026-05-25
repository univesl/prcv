"""
Attention UNet: UNet with Attention Gates
Reference: Oktay et al., "Attention U-Net: Learning Where to Look for the Pancreas", MICCAI 2018

This model adds attention gates to the skip connections of UNet,
allowing the model to focus on relevant regions of the encoder features.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Standard convolutional block."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class AttentionGate(nn.Module):
    """
    Attention Gate (AG) module.
    
    Learns to focus on relevant regions of the skip connection features
    by using the decoder features as context.
    
    Args:
        F_g: Number of channels in gating signal (from decoder)
        F_l: Number of channels in input feature (from encoder/skip)
        F_int: Number of intermediate channels
    """

    def __init__(self, F_g: int, F_l: int, F_int: int):
        super().__init__()
        # Gating signal transformation (from decoder)
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, bias=False),
            nn.BatchNorm2d(F_int),
        )
        
        # Skip connection feature transformation
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, bias=False),
            nn.BatchNorm2d(F_int),
        )
        
        # Attention coefficient generation
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            g: Gating signal from decoder [B, F_g, H, W]
            x: Skip connection feature from encoder [B, F_l, H, W]
        
        Returns:
            Attended feature [B, F_l, H, W]
        """
        # Transform gating signal and skip feature
        g1 = self.W_g(g)  # [B, F_int, H, W]
        x1 = self.W_x(x)  # [B, F_int, H, W]
        
        # Add and activate
        psi = self.relu(g1 + x1)  # [B, F_int, H, W]
        
        # Generate attention coefficients
        psi = self.psi(psi)  # [B, 1, H, W]
        
        # Apply attention to skip feature
        return x * psi  # [B, F_l, H, W]


class UpBlockWithAttention(nn.Module):
    """Upsampling block with attention gate on skip connection."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.attention = AttentionGate(
            F_g=out_channels,      # Gating signal channels after upsampling
            F_l=skip_channels,     # Skip connection channels
            F_int=out_channels // 2,  # Intermediate channels
        )
        self.conv = ConvBlock(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        # Upsample decoder feature
        x = self.up(x)  # [B, out_channels, H*2, W*2]
        
        # Apply attention to skip connection
        skip_attended = self.attention(g=x, x=skip)  # [B, skip_channels, H*2, W*2]
        
        # Concatenate and convolve
        x = torch.cat([x, skip_attended], dim=1)
        return self.conv(x)


class AttentionUNet(nn.Module):
    """
    Attention UNet: UNet with attention gates on skip connections.
    
    Architecture:
    - Encoder: Standard UNet encoder (4 stages)
    - Bottleneck: Standard convolution block
    - Decoder: Upsampling with attention gates + concatenation
    - Attention: Applied to each skip connection
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 4,
        base_channels: int = 32,
    ):
        super().__init__()
        c1, c2, c3, c4, c5 = (
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
            base_channels * 16,
        )

        # Encoder
        self.enc1 = ConvBlock(in_channels, c1)
        self.pool1 = nn.MaxPool2d(2)
        
        self.enc2 = ConvBlock(c1, c2)
        self.pool2 = nn.MaxPool2d(2)
        
        self.enc3 = ConvBlock(c2, c3)
        self.pool3 = nn.MaxPool2d(2)
        
        self.enc4 = ConvBlock(c3, c4)
        self.pool4 = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = ConvBlock(c4, c5)

        # Decoder with attention gates
        self.dec4 = UpBlockWithAttention(c5, c4, c4)
        self.dec3 = UpBlockWithAttention(c4, c3, c3)
        self.dec2 = UpBlockWithAttention(c3, c2, c2)
        self.dec1 = UpBlockWithAttention(c2, c1, c1)

        # Final segmentation head
        self.head = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        e1 = self.enc1(x)           # [B, c1, H, W]
        e2 = self.enc2(self.pool1(e1))  # [B, c2, H/2, W/2]
        e3 = self.enc3(self.pool2(e2))  # [B, c3, H/4, W/4]
        e4 = self.enc4(self.pool3(e3))  # [B, c4, H/8, W/8]

        # Bottleneck
        b = self.bottleneck(self.pool4(e4))  # [B, c5, H/16, W/16]

        # Decoder with attention gates
        d4 = self.dec4(b, e4)   # [B, c4, H/8, W/8]
        d3 = self.dec3(d4, e3)  # [B, c3, H/4, W/4]
        d2 = self.dec2(d3, e2)  # [B, c2, H/2, W/2]
        d1 = self.dec1(d2, e1)  # [B, c1, H, W]

        # Output
        return self.head(d1)
