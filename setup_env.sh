#!/bin/bash
# 服务器端环境配置脚本
# 在服务器上执行: bash setup_env.sh

set -e

echo "=== Step 1: 创建 conda 环境 ==="
conda create -n dg_mamba python=3.10 -y
source activate dg_mamba

echo "=== Step 2: 安装基础包 ==="
conda install numpy scipy matplotlib scikit-image scikit-learn -y
conda install pillow tqdm pyyaml -y
pip install einops

echo "=== Step 3: 安装 PyTorch (CUDA 11.8) ==="
pip install torch==2.1.1 torchvision==0.16.1 torchaudio==2.1.1 \
    --index-url https://download.pytorch.org/whl/cu118

echo "=== Step 4: 安装 mamba-ssm ==="
pip install packaging
pip install mamba-ssm==1.1.3

echo "=== Step 5: 验证安装 ==="
python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA: {torch.version.cuda}')
print(f'GPU: {torch.cuda.get_device_name(0)}')
print(f'GPU Count: {torch.cuda.device_count()}')
"

python -c "
from mamba_ssm import Mamba
print('mamba-ssm imported successfully!')
"

echo "=== 环境配置完成 ==="
echo "请运行: python train_unet.py --config configs/acdc_dg_mamba_unet.yaml"
