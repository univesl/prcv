from __future__ import annotations

import argparse
from pathlib import Path
import random
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.acdc import ACDCSliceDataset
from models.hybrid_unet import HybridUNet
from models.hybrid_unet_gated import HybridUNetGated
from models.hybrid_unet_multiscan import HybridUNetMultiScan
from models.dg_mamba_unet import DG_MambaUNet
from models.unet import UNet
from models.u_mamba import UMamba
from models.attention_unet import AttentionUNet


def build_model(model_cfg: dict) -> nn.Module:
    name = str(model_cfg.get("name", "unet")).lower()
    common_kwargs = {
        "in_channels": int(model_cfg["in_channels"]),
        "num_classes": int(model_cfg["num_classes"]),
        "base_channels": int(model_cfg["base_channels"]),
    }

    if name == "unet":
        return UNet(**common_kwargs)

    if name == "hybrid_unet":
        return HybridUNet(
            **common_kwargs,
            mamba_d_state=int(model_cfg.get("mamba_d_state", 16)),
            mamba_d_conv=int(model_cfg.get("mamba_d_conv", 4)),
            mamba_expand=int(model_cfg.get("mamba_expand", 2)),
        )

    if name == "hybrid_unet_multiscan":
        return HybridUNetMultiScan(
            **common_kwargs,
            mamba_d_state=int(model_cfg.get("mamba_d_state", 16)),
            mamba_d_conv=int(model_cfg.get("mamba_d_conv", 4)),
            mamba_expand=int(model_cfg.get("mamba_expand", 2)),
        )

    if name == "hybrid_unet_gated":
        return HybridUNetGated(
            **common_kwargs,
            mamba_d_state=int(model_cfg.get("mamba_d_state", 16)),
            mamba_d_conv=int(model_cfg.get("mamba_d_conv", 4)),
            mamba_expand=int(model_cfg.get("mamba_expand", 2)),
        )

    if name == "dg_mamba_unet":
        return DG_MambaUNet(
            **common_kwargs,
            mamba_d_state=int(model_cfg.get("mamba_d_state", 16)),
            mamba_d_conv=int(model_cfg.get("mamba_d_conv", 4)),
            mamba_expand=int(model_cfg.get("mamba_expand", 2)),
        )

    if name == "u_mamba":
        return UMamba(
            **common_kwargs,
            mamba_d_state=int(model_cfg.get("mamba_d_state", 16)),
            mamba_d_conv=int(model_cfg.get("mamba_d_conv", 4)),
            mamba_expand=int(model_cfg.get("mamba_expand", 2)),
        )

    if name == "attention_unet":
        return AttentionUNet(
            **common_kwargs,
        )

    raise ValueError(f"Unsupported model name: {name}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, num_classes: int, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.softmax(logits, dim=1)
    target_1h = F.one_hot(target, num_classes=num_classes).permute(0, 3, 1, 2).float()

    dims = (0, 2, 3)
    intersection = torch.sum(probs * target_1h, dims)
    cardinality = torch.sum(probs + target_1h, dims)
    dice = (2.0 * intersection + eps) / (cardinality + eps)

    return 1.0 - dice[1:].mean()


def compute_metrics(logits: torch.Tensor, target: torch.Tensor, num_classes: int, eps: float = 1e-6) -> dict:
    """
    Compute segmentation metrics: Dice, Jaccard (JI), Sensitivity (Sen), Specificity (Spe)
    All metrics are computed for foreground classes (1 to num_classes-1) and averaged.
    """
    pred = torch.argmax(logits, dim=1)
    
    dice_scores = []
    jaccard_scores = []
    sensitivity_scores = []
    specificity_scores = []
    
    for cls in range(1, num_classes):
        pred_c = (pred == cls).float()
        target_c = (target == cls).float()
        
        intersection = (pred_c * target_c).sum()
        union = ((pred_c + target_c) > 0).float().sum()
        pred_sum = pred_c.sum()
        target_sum = target_c.sum()
        
        # Dice: 2*|A∩B| / (|A|+|B|)
        if pred_sum + target_sum == 0:
            dice_scores.append(1.0)
        else:
            dice_scores.append(float((2.0 * intersection + eps) / (pred_sum + target_sum + eps)))
        
        # Jaccard (IoU): |A∩B| / |A∪B|
        if union == 0:
            jaccard_scores.append(1.0)
        else:
            jaccard_scores.append(float((intersection + eps) / (union + eps)))
        
        # Sensitivity (Recall): |A∩B| / |B|
        if target_sum == 0:
            sensitivity_scores.append(1.0)
        else:
            sensitivity_scores.append(float((intersection + eps) / (target_sum + eps)))
        
        # Specificity: |¬A∩¬B| / |¬B|
        neg_pred_c = 1.0 - pred_c
        neg_target_c = 1.0 - target_c
        true_neg = (neg_pred_c * neg_target_c).sum()
        neg_target_sum = neg_target_c.sum()
        
        if neg_target_sum == 0:
            specificity_scores.append(1.0)
        else:
            specificity_scores.append(float((true_neg + eps) / (neg_target_sum + eps)))
    
    return {
        "dice": float(np.mean(dice_scores)),
        "jaccard": float(np.mean(jaccard_scores)),
        "sensitivity": float(np.mean(sensitivity_scores)),
        "specificity": float(np.mean(specificity_scores)),
    }


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: AdamW | None,
    device: torch.device,
    num_classes: int,
    amp: bool,
) -> Dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)

    ce_loss = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=amp and device.type == "cuda")

    total_loss = 0.0
    total_dice = 0.0
    total_jaccard = 0.0
    total_sensitivity = 0.0
    total_specificity = 0.0

    for batch in tqdm(loader, leave=False):
        image = batch["image"].to(device)
        mask = batch["mask"].to(device)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            with torch.cuda.amp.autocast(enabled=amp and device.type == "cuda"):
                logits = model(image)
                loss = ce_loss(logits, mask) + soft_dice_loss(logits, mask, num_classes=num_classes)

            if is_train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        total_loss += float(loss.item())
        metrics = compute_metrics(logits.detach(), mask, num_classes=num_classes)
        total_dice += metrics["dice"]
        total_jaccard += metrics["jaccard"]
        total_sensitivity += metrics["sensitivity"]
        total_specificity += metrics["specificity"]

    n = max(len(loader), 1)
    return {
        "loss": total_loss / n,
        "dice": total_dice / n,
        "jaccard": total_jaccard / n,
        "sensitivity": total_sensitivity / n,
        "specificity": total_specificity / n,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/acdc_unet.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["data"]["seed"])
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = Path(cfg["train"]["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    common_ds_kwargs = {
        "root": cfg["data"]["root"],
        "image_size": int(cfg["data"]["image_size"]),
        "train_ratio": float(cfg["data"]["train_ratio"]),
        "val_ratio": float(cfg["data"]["val_ratio"]),
        "seed": seed,
    }
    train_ds = ACDCSliceDataset(split="train", **common_ds_kwargs)
    val_ds = ACDCSliceDataset(split="val", **common_ds_kwargs)
    test_ds = ACDCSliceDataset(split="test", **common_ds_kwargs)

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=True,
        num_workers=int(cfg["data"]["num_workers"]),
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["data"]["num_workers"]),
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["data"]["num_workers"]),
        pin_memory=True,
    )

    model = build_model(cfg["model"]).to(device)
    optimizer = AdamW(model.parameters(), lr=float(cfg["train"]["lr"]), weight_decay=float(cfg["train"]["weight_decay"]))

    best_val_dice = -1.0
    model_name = str(cfg["model"].get("name", "unet")).lower()
    best_path = save_dir / f"best_{model_name}.pt"
    num_classes = int(cfg["model"]["num_classes"])
    amp = bool(cfg["eval"]["amp"])

    for epoch in range(1, int(cfg["train"]["epochs"]) + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, device, num_classes=num_classes, amp=amp)
        val_metrics = run_epoch(model, val_loader, None, device, num_classes=num_classes, amp=amp)

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_metrics['loss']:.4f} train_dice={train_metrics['dice']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} val_dice={val_metrics['dice']:.4f} "
            f"val_ji={val_metrics['jaccard']:.4f} val_sen={val_metrics['sensitivity']:.4f} val_spe={val_metrics['specificity']:.4f}"
        )

        if val_metrics["dice"] > best_val_dice:
            best_val_dice = val_metrics["dice"]
            torch.save({"model": model.state_dict(), "config": cfg, "val_dice": best_val_dice}, best_path)

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    test_metrics = run_epoch(model, test_loader, None, device, num_classes=num_classes, amp=amp)
    print(f"Best val dice={best_val_dice:.4f}")
    print(f"Test metrics: loss={test_metrics['loss']:.4f} | dice={test_metrics['dice']:.4f} | "
          f"ji={test_metrics['jaccard']:.4f} | sen={test_metrics['sensitivity']:.4f} | spe={test_metrics['specificity']:.4f}")


if __name__ == "__main__":
    main()
