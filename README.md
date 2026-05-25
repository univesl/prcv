# DG-MambaUNet: Dynamic Gated Fusion of UNet and Mamba for Medical Image Segmentation

This repository contains the implementation of DG-MambaUNet, a hybrid architecture combining CNN and State Space Models (Mamba) for medical image segmentation.

## Overview

DG-MambaUNet explores the integration of Mamba's global modeling capabilities with CNN's local feature extraction for improved medical image segmentation. The architecture features:

- **Hierarchical Heterogeneous Encoder**: Combines CNN layers (shallow) with Mamba blocks (deep)
- **Dynamic Gated Skip Connections (DG-Skip)**: Adaptive feature fusion between encoder and decoder
- **Multi-scale Feature Processing**: Bidirectional scanning for comprehensive spatial understanding

## Current Status

### Experimental Results (ACDC Dataset)

| Model | Val Dice | Test Dice | Notes |
|-------|----------|-----------|-------|
| UNet (baseline) | 0.8962 | - | Pure CNN |
| HybridUNet | 0.8632 | - | CNN + 2-layer Mamba |
| HybridUNet-Gated | 0.8660 | - | With DG-Skip |
| DG-MambaUNet (A100) | 0.8704 | 0.8821 | Full Mamba + CUDA |

**Key Finding**: Current implementation shows that **excessive Mamba usage degrades performance** compared to pure CNN (UNet: 89.6% vs DG-MambaUNet: 88.2%).

### Critical Issues Identified

1. **Architecture Mismatch**: Implemented full Mamba encoder instead of hierarchical CNN+Mamba
2. **DG-Skip Position**: Gate incorrectly placed at encoder output instead of skip connection
3. **BE-Loss Missing**: Boundary Enhancement Loss not implemented
4. **Over-engineering**: Multi-directional scanning may be unnecessary

## Repository Structure

```
.
├── models/                 # Model implementations
│   ├── unet.py            # UNet baseline
│   ├── hybrid_unet.py     # CNN + Mamba hybrid
│   ├── dg_mamba_unet.py   # DG-MambaUNet (main model)
│   ├── mamba_block.py     # Mamba blocks (PyTorch + CUDA)
│   ├── gates.py           # Dynamic gate implementations
│   └── attention_unet.py  # Attention UNet reference
├── datasets/              # Dataset loaders
│   └── acdc.py           # ACDC dataset
├── configs/               # Configuration files
│   ├── acdc_unet.yaml
│   ├── acdc_hybrid_unet.yaml
│   └── acdc_dg_mamba_unet.yaml
├── train_unet.py         # Training script
├── requirements.txt      # Dependencies
└── README.md            # This file
```

## Installation

### Requirements
- Python 3.10+
- PyTorch 2.1.1
- CUDA 11.8 (for GPU support)

### Setup

```bash
# Create conda environment
conda create -n dg_mamba python=3.10
conda activate dg_mamba

# Install PyTorch
pip install torch==2.1.1 torchvision==0.16.1 --index-url https://download.pytorch.org/whl/cu118

# Install other dependencies
pip install -r requirements.txt

# For A100 with official mamba-ssm (Linux only)
pip install mamba-ssm==1.2.2
```

### Windows Users
On Windows, the code falls back to pure PyTorch Mamba implementation (slower but functional).

## Usage

### Training

```bash
# UNet baseline
python train_unet.py --config configs/acdc_unet.yaml

# Hybrid UNet
python train_unet.py --config configs/acdc_hybrid_unet.yaml

# DG-MambaUNet
python train_unet.py --config configs/acdc_dg_mamba_unet.yaml
```

### Configuration

Edit YAML configs in `configs/` to adjust:
- `data.root`: Path to dataset
- `train.batch_size`: Batch size (8 for A100, 2 for RTX 5060)
- `train.epochs`: Number of training epochs
- `model.*`: Model architecture parameters

## Key Findings & Future Work

### What Works
- ✅ UNet baseline is strong (89.6% Dice)
- ✅ Official mamba-ssm CUDA implementation is fast
- ✅ A100 enables larger batch sizes (8 vs 2)

### What Doesn't Work (Yet)
- ❌ Full Mamba encoder loses local details
- ❌ DG-Skip position needs correction
- ❌ BE-Loss not implemented

### Planned Improvements
1. **Fix Hierarchical Encoder**: Implement true CNN (shallow) + Mamba (deep) architecture
2. **Correct DG-Skip**: Move gate to proper skip connection location
3. **Implement BE-Loss**: Add boundary enhancement loss
4. **Ablation Studies**: Systematically evaluate each component

## Hardware Requirements

| Hardware | VRAM | batch_size | mamba-ssm | Speed |
|----------|------|------------|-----------|-------|
| RTX 5060 Laptop | 8GB | 2 | ❌ PyTorch only | ~1 it/s |
| A100 (80GB) | 80GB | 8 | ✅ CUDA | ~15 it/s |

## Citation

If you use this code, please cite:

```bibtex
@article{dg_mamba_unet_2025,
  title={DG-MambaUNet: Dynamic Gated Fusion of UNet and Mamba for Medical Image Segmentation},
  year={2025}
}
```

## License

This project is for research purposes only.

## Acknowledgments

- Mamba implementation based on [state-spaces/mamba](https://github.com/state-spaces/mamba)
- UNet architecture inspired by [Attention UNet](https://arxiv.org/abs/1804.03999)
