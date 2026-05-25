#!/bin/bash
# DG-MambaUNet training script for A100
cd /home/liubin/dg_mamba_project
export PYTHONPATH=/home/liubin/dg_mamba_project:$PYTHONPATH
/home/liubin/miniconda3/envs/dg_mamba/bin/python train_unet.py --config configs/acdc_dg_mamba_unet.yaml
