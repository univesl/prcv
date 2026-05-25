"""Benchmark: scan_downsample=2 speedup."""
import torch
import time

device = torch.device("cuda")
print(f"CUDA: {torch.cuda.is_available()}, Device: {torch.cuda.get_device_name(0)}")

from models.mamba_block import MambaBlock2D, MultiScanMambaBlock2D

# Test MambaBlock2D with scan_downsample=2
print("\n--- MambaBlock2D (scan_downsample=2) ---")
block = MambaBlock2D(64, scan_downsample=2).to(device)
x = torch.randn(2, 64, 64, 64, device=device)  # L=4096 -> L=1024
torch.cuda.synchronize()
t0 = time.time()
out = block(x)
torch.cuda.synchronize()
print(f"  OK: {x.shape} -> {out.shape}, time={time.time()-t0:.3f}s")

# Test MultiScanMambaBlock2D with scan_downsample=2
print("\n--- MultiScanMambaBlock2D (scan_downsample=2) ---")
msblock = MultiScanMambaBlock2D(64, scan_downsample=2).to(device)
x = torch.randn(2, 64, 64, 64, device=device)
torch.cuda.synchronize()
t0 = time.time()
out = msblock(x)
torch.cuda.synchronize()
print(f"  OK: {x.shape} -> {out.shape}, time={time.time()-t0:.3f}s")

# Full DG-MambaUNet forward+backward
print("\n--- DG-MambaUNet (full model) ---")
from models.dg_mamba_unet import DG_MambaUNet
model = DG_MambaUNet(in_channels=1, num_classes=4, base_channels=32).to(device)
model.train()
x = torch.randn(2, 1, 256, 256, device=device)
target = torch.randint(0, 4, (2, 256, 256), device=device)
torch.cuda.synchronize()
t0 = time.time()
out = model(x)
loss = torch.nn.CrossEntropyLoss()(out, target)
loss.backward()
torch.cuda.synchronize()
print(f"  OK: loss={loss.item():.4f}, time={time.time()-t0:.2f}s")

# Estimate training time
per_batch = time.time() - t0
batches = 660
print(f"\n--- Estimate ---")
print(f"  Per batch: ~{per_batch:.1f}s")
print(f"  Per epoch: ~{per_batch * batches / 60:.1f} min")
print(f"  50 epochs: ~{per_batch * batches * 50 / 3600:.1f} hours")
