import torch
from pathlib import Path

runs_dir = Path('D:/paper/code/runs')
models = {
    'UNet': 'acdc_unet/best_unet.pt',
    'HybridUNet': 'acdc_hybrid_unet/best_hybrid_unet.pt',
    'HybridUNet-Gated': 'acdc_hybrid_unet_gated/best_hybrid_unet_gated.pt',
    'DG-MambaUNet': 'acdc_dg_mamba_unet/best_dg_mamba_unet.pt',
}

print('=' * 70)
print('ACDC Dataset - All Model Results')
print('=' * 70)

for name, path in models.items():
    ckpt_path = runs_dir / path
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location='cpu')
        val_dice = ckpt.get('val_dice', 'N/A')
        config = ckpt.get('config', {})
        model_cfg = config.get('model', {})
        train_cfg = config.get('train', {})
        
        print(f'\n--- {name} ---')
        print(f'  Best Val Dice: {val_dice}')
        print(f'  Model config: {model_cfg}')
        print(f'  Train config: batch_size={train_cfg.get("batch_size")}, epochs={train_cfg.get("epochs")}, lr={train_cfg.get("lr")}')
        print(f'  Save dir: {train_cfg.get("save_dir")}')
    else:
        print(f'\n--- {name} --- NOT FOUND')

print('\n' + '=' * 70)
