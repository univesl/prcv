import torch
from pathlib import Path

runs_dir = Path('runs')
models = {
    'UNet': 'acdc_unet/best_unet.pt',
    'HybridUNet': 'acdc_hybrid_unet/best_hybrid_unet.pt',
    'HybridUNet-MultiScan': 'acdc_hybrid_unet_multiscan/best_hybrid_unet_multiscan.pt',
    'HybridUNet-Gated': 'acdc_hybrid_unet_gated/best_hybrid_unet_gated.pt',
    'DG-MambaUNet': 'acdc_dg_mamba_unet/best_dg_mamba_unet.pt',
}

print('='*60)
print('ACDC Dataset - Model Results Summary')
print('='*60)

for name, path in models.items():
    ckpt_path = runs_dir / path
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location='cpu')
        val_dice = ckpt.get('val_dice', 'N/A')
        print(f'{name:25s} | Best Val Dice: {val_dice}')
    else:
        print(f'{name:25s} | Model not found')

print('='*60)
