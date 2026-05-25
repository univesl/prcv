"""Quick diagnostic: check if MultiScanMambaStage produces valid outputs."""
import torch
import sys

# Test 1: MambaBlock2D (used by HybridUNet - works fine)
print("=" * 60)
print("Test 1: MambaBlock2D (HybridUNet uses this)")
print("=" * 60)
from models.mamba_block import MambaBlock2D, MambaStage, MultiScanMambaBlock2D, MultiScanMambaStage

block = MambaBlock2D(64)
x = torch.randn(1, 64, 64, 64)
out = block(x)
print(f"  Input:  {x.shape}, mean={x.mean():.4f}, std={x.std():.4f}")
print(f"  Output: {out.shape}, mean={out.mean():.4f}, std={out.std():.4f}")
print(f"  Diff:   {(out - x).abs().mean():.6f}")
print()

# Test 2: MultiScanMambaBlock2D
print("=" * 60)
print("Test 2: MultiScanMambaBlock2D (MultiScan uses this)")
print("=" * 60)
msblock = MultiScanMambaBlock2D(64)
x = torch.randn(1, 64, 64, 64)
out = msblock(x)
print(f"  Input:  {x.shape}, mean={x.mean():.4f}, std={x.std():.4f}")
print(f"  Output: {out.shape}, mean={out.mean():.4f}, std={out.std():.4f}")
print(f"  Diff:   {(out - x).abs().mean():.6f}")
print()

# Test 3: MambaStage (used by HybridUNet - works fine)
print("=" * 60)
print("Test 3: MambaStage (HybridUNet uses this)")
print("=" * 60)
stage = MambaStage(64, 128, downsample=True)
x = torch.randn(1, 64, 64, 64)
out = stage(x)
print(f"  Input:  {x.shape}")
print(f"  Output: {out.shape}, mean={out.mean():.4f}, std={out.std():.4f}")
print()

# Test 4: MultiScanMambaStage
print("=" * 60)
print("Test 4: MultiScanMambaStage (MultiScan/DG-MambaUNet uses this)")
print("=" * 60)
msstage = MultiScanMambaStage(64, 128, downsample=True)
x = torch.randn(1, 64, 64, 64)
out = msstage(x)
print(f"  Input:  {x.shape}")
print(f"  Output: {out.shape}, mean={out.mean():.4f}, std={out.std():.4f}")
print()

# Test 5: Full model forward pass comparison
print("=" * 60)
print("Test 5: Full model comparison (1 batch)")
print("=" * 60)

from models.hybrid_unet import HybridUNet
from models.hybrid_unet_multiscan import HybridUNetMultiScan
from models.dg_mamba_unet import DG_MambaUNet

x = torch.randn(1, 1, 256, 256)

for ModelClass, name in [(HybridUNet, "HybridUNet"), (HybridUNetMultiScan, "HybridUNetMultiScan"), (DG_MambaUNet, "DG-MambaUNet")]:
    model = ModelClass(in_channels=1, num_classes=4, base_channels=32)
    model.eval()
    with torch.no_grad():
        out = model(x)
    probs = torch.softmax(out, dim=1)
    pred = torch.argmax(out, dim=1)
    unique_classes = torch.unique(pred)
    print(f"  {name:25s}: output={out.shape}, prob_mean={probs.mean():.4f}, "
          f"prob_std={probs.std():.4f}, unique_classes={unique_classes.tolist()}")
    print(f"    Class distribution: ", end="")
    for c in range(4):
        count = (pred == c).sum().item()
        total = pred.numel()
        print(f"{c}:{count/total*100:.1f}% ", end="")
    print()
    print()

# Test 6: Check gradient flow
print("=" * 60)
print("Test 6: Gradient flow check")
print("=" * 60)

for ModelClass, name in [(HybridUNet, "HybridUNet"), (HybridUNetMultiScan, "HybridUNetMultiScan"), (DG_MambaUNet, "DG-MambaUNet")]:
    model = ModelClass(in_channels=1, num_classes=4, base_channels=32)
    model.train()
    x = torch.randn(1, 1, 256, 256)
    target = torch.randint(0, 4, (1, 256, 256))
    
    out = model(x)
    loss = torch.nn.CrossEntropyLoss()(out, target)
    loss.backward()
    
    # Check gradient norms for each parameter
    grad_norms = []
    for name_p, p in model.named_parameters():
        if p.grad is not None:
            grad_norms.append((name_p, p.grad.norm().item()))
    
    # Find params with zero or very small gradients
    zero_grad = [(n, g) for n, g in grad_norms if g < 1e-8]
    max_grad = max(grad_norms, key=lambda x: x[1])
    min_grad = min(grad_norms, key=lambda x: x[1])
    
    print(f"  {name:25s}: loss={loss.item():.4f}, "
          f"max_grad={max_grad[1]:.6f} ({max_grad[0]}), "
          f"min_grad={min_grad[1]:.8f} ({min_grad[0]})")
    if zero_grad:
        print(f"    WARNING: {len(zero_grad)} params with near-zero gradients!")
        for n, g in zero_grad[:5]:
            print(f"      {n}: {g:.10f}")
    else:
        print(f"    All {len(grad_norms)} params have non-zero gradients.")
    print()

print("=" * 60)
print("Diagnostic complete.")
print("=" * 60)
