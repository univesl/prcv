"""
Mamba blocks for 2D image processing.
Supports both official mamba-ssm (CUDA) and pure PyTorch fallback.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# Try to import official mamba-ssm
try:
    from mamba_ssm import Mamba
    MAMBA_SSM_AVAILABLE = True
except ImportError:
    MAMBA_SSM_AVAILABLE = False


class SelectiveSSM(nn.Module):
    """
    Selective State Space Model.
    Uses official mamba-ssm (CUDA) if available, otherwise falls back to pure PyTorch.
    """

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_model * expand
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand

        # Input/output projections
        self.in_proj = nn.Linear(d_model, self.d_inner, bias=False)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        if MAMBA_SSM_AVAILABLE:
            # Use official CUDA implementation
            self.mamba = Mamba(
                d_model=self.d_inner,
                d_state=d_state,
                d_conv=d_conv,
                expand=1,  # Already expanded in d_inner
            )
            self._use_official = True
        else:
            # Fallback to pure PyTorch
            self._init_pytorch_impl()
            self._use_official = False

    def _init_pytorch_impl(self):
        """Initialize pure PyTorch implementation."""
        self.dt_rank = max(16, self.d_model // 16)

        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner,
            kernel_size=self.d_conv, padding=self.d_conv - 1,
            groups=self.d_inner, bias=False,
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * self.d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        A = torch.arange(1, self.d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.D._no_weight_decay = True

        dt_init_std = self.dt_rank ** -0.5 * 0.02
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, L, D]
        Returns:
            y: [B, L, D]
        """
        x = self.in_proj(x)

        if self._use_official:
            x = self.mamba(x)
        else:
            x = self._forward_pytorch(x)

        return self.out_proj(x)

    def _forward_pytorch(self, x: torch.Tensor) -> torch.Tensor:
        """Pure PyTorch forward (fallback)."""
        B, L, ED = x.shape

        A = -torch.exp(self.A_log.float())
        D = self.D.float()

        # Compute delta, B, C
        deltaBC = self.x_proj(x)
        delta, B_param, C = torch.split(deltaBC, [self.dt_rank, self.d_state, self.d_state], dim=-1)

        delta = delta.transpose(1, 2)
        delta = self.dt_proj.weight @ delta
        delta = delta.transpose(1, 2)
        delta = F.softplus(delta + self.dt_proj.bias)

        # Conv1d
        x_conv = x.transpose(1, 2)
        x_conv = self.conv1d(x_conv)[:, :, :L]
        x_conv = x_conv.transpose(1, 2)
        x_conv = F.silu(x_conv)

        # Selective scan
        y = self._selective_scan(x_conv, delta, A, B_param, C, D)
        return y

    def _selective_scan(self, x, delta, A, B, C, D):
        """Selective scan (sequential, for fallback only)."""
        Bsz, L, ED = x.shape
        N = A.shape[1]

        dA = torch.exp(delta.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))
        dB = delta.unsqueeze(-1) * B.unsqueeze(2)

        dA_flat = dA.reshape(Bsz * ED, L, N)
        dBx = (dB * x.unsqueeze(-1)).reshape(Bsz * ED, L, N)

        h = torch.zeros(Bsz * ED, N, device=x.device, dtype=x.dtype)
        hs = torch.empty(Bsz * ED, L, N, device=x.device, dtype=x.dtype)
        for t in range(L):
            h = dA_flat[:, t] * h + dBx[:, t]
            hs[:, t] = h

        h = hs.reshape(Bsz, ED, L, N).permute(0, 2, 1, 3)
        y = (h * C.unsqueeze(2)).sum(dim=-1) + D * x
        return y


class MambaBlock2D(nn.Module):
    """
    2D Mamba block for image feature maps.
    Input/output shape: [B, C, H, W]
    """

    def __init__(self, channels: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.ssm = SelectiveSSM(channels, d_state=d_state, d_conv=d_conv, expand=expand)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        residual = x

        x = x.flatten(2).transpose(1, 2)  # [B, H*W, C]
        x = self.norm(x)
        x = self.ssm(x)
        x = x.transpose(1, 2).reshape(b, c, h, w)

        return x + residual


class MultiScanMambaBlock2D(nn.Module):
    """
    Bidirectional scanning Mamba block.
    Scans in forward and backward directions, then fuses.
    Input/output shape: [B, C, H, W]
    """

    def __init__(self, channels: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.ssm = SelectiveSSM(channels, d_state=d_state, d_conv=d_conv, expand=expand)
        self.fusion_weight = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        residual = x

        # Forward scan
        seq_fwd = x.flatten(2).transpose(1, 2)
        fwd_out = self.ssm(self.norm(seq_fwd))

        # Backward scan
        seq_bwd = x.flip(-1).flatten(2).transpose(1, 2)
        bwd_out = self.ssm(self.norm(seq_bwd))

        # Reshape back
        _, seq_len, _ = fwd_out.shape
        feat_size = int(seq_len ** 0.5)
        fwd_out = fwd_out.transpose(1, 2).reshape(b, c, feat_size, feat_size)
        bwd_out = bwd_out.transpose(1, 2).reshape(b, c, feat_size, feat_size).flip(-1)

        # Weighted fusion
        w = torch.sigmoid(self.fusion_weight)
        out = w * fwd_out + (1 - w) * bwd_out

        return out + residual


class MambaStage(nn.Module):
    """Mamba stage with optional downsampling."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        downsample: bool = True,
    ):
        super().__init__()
        self.pool = nn.MaxPool2d(2) if downsample else nn.Identity()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.block1 = MambaBlock2D(out_channels, d_state=d_state, d_conv=d_conv, expand=expand)
        self.block2 = MambaBlock2D(out_channels, d_state=d_state, d_conv=d_conv, expand=expand)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(x)
        x = self.proj(x)
        x = self.block1(x)
        x = self.block2(x)
        return x


class MultiScanMambaStage(nn.Module):
    """Multi-scan Mamba stage with optional downsampling."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        downsample: bool = True,
    ):
        super().__init__()
        self.pool = nn.MaxPool2d(2) if downsample else nn.Identity()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.block1 = MultiScanMambaBlock2D(out_channels, d_state=d_state, d_conv=d_conv, expand=expand)
        self.block2 = MultiScanMambaBlock2D(out_channels, d_state=d_state, d_conv=d_conv, expand=expand)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(x)
        x = self.proj(x)
        x = self.block1(x)
        x = self.block2(x)
        return x
