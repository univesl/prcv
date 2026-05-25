"""Quick GPU verification for new Mamba implementation."""
import torch
import time

device = torch.device("cuda")
print(f"CUDA: {torch.cuda.is_available()}, Device: {torch.cuda.get_device_name(0)}")

from models.mamba_block import SelectiveSSM

# Test 1: Basic SSM block
print("\n--- Test 1: SelectiveSSM ---")
ssm = SelectiveSSM(64, d_state=16, d_conv=4, expand=2).to(device)
x = torch.randn(2, 1024, 64, device=device)
t0 = time.time()
out = ssm(x)
print(f"  OK: {x.shape} -> {out.shape}, device={out.device}, time={time.time()-t0:.3f}s")

# Test 2: Full HybridUNet forward+backward
print("\n--- Test 2: HybridUNet ---")
from models.hybrid_unet import HybridUNet
model = HybridUNet(in_channels=1, num_classes=4, base_channels=32).to(device)
model.train()
x = torch.randn(2, 1, 256, 256, device=device)
target = torch.randint(0, 4, (2, 256, 256), device=device)
t0 = time.time()
out = model(x)
loss = torch.nn.CrossEntropyLoss()(out, target)
loss.backward()
print(f"  OK: loss={loss.item():.4f}, time={time.time()-t0:.2f}s, all_gpu={all(p.device.type=='cuda' for p in model.parameters())}")

# Test 3: Full DG-MambaUNet forward+backward
print("\n--- Test 3: DG-MambaUNet ---")
from models.dg_mamba_unet import DG_MambaUNet
model = DG_MambaUNet(in_channels=1, num_classes=4, base_channels=32).to(device)
model.train()
t0 = time.time()
out = model(x)
loss = torch.nn.CrossEntropyLoss()(out, target)
loss.backward()
print(f"  OK: loss={loss.item():.4f}, time={time.time()-t0:.2f}s, all_gpu={all(p.device.type=='cuda' for p in model.parameters())}")

print("\nAll tests passed! Mamba runs on GPU.")
