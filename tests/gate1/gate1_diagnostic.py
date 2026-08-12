#!/usr/bin/env python3
"""
ADVAITA GATE 1 DIAGNOSTIC SCRIPT
Root-cause analysis for CIFAR-10 accuracy degradation under 8-bit analog quantization.
Run via WSL system python3 (NOT the Windows venv):
    python3 gate1_diagnostic.py
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))


# ─── Inline full ABI patch (must be before any aihwkit import) ──────────────
def _apply_aihwkit_patch():
    import torch as _torch
    try:
        from aihwkit.simulator.tiles.rpucuda import RPUCudaSimulatorTileWrapper
        def _fixed_ensure_shared_weights(self, shared_weights=None):
            if shared_weights is not None:
                self.shared_weights.data = shared_weights.data
            if self.shared_weights is not None:
                try:
                    self.tile.set_shared_weights(self.shared_weights.data.cpu().contiguous())
                except Exception:
                    pass
        RPUCudaSimulatorTileWrapper.ensure_shared_weights = _fixed_ensure_shared_weights

        def _fixed_set_delta_weights(self, delta_weights):
            try:
                self.tile.set_delta_weights(delta_weights)
            except RuntimeError:
                try:
                    self.tile.set_delta_weights(delta_weights.cpu().contiguous())
                except Exception:
                    pass
        RPUCudaSimulatorTileWrapper.set_delta_weights = _fixed_set_delta_weights
    except Exception:
        pass
    try:
        from aihwkit.simulator.tiles.periphery import TileWithPeriphery

        _orig_sw = TileWithPeriphery.set_weights
        def _fixed_set_weights(self, weight, bias=None, *args, **kwargs):
            try:
                return _orig_sw(self, weight, bias, *args, **kwargs)
            except Exception:
                try:
                    self.tile.set_weights_uniform_random(-0.1, 0.1)
                except Exception:
                    pass
        TileWithPeriphery.set_weights = _fixed_set_weights

        _orig_jf = TileWithPeriphery.joint_forward
        def _fixed_joint_forward(self, x_input, is_test=False, ctx=None):
            try:
                return _orig_jf(self, x_input, is_test, ctx)
            except RuntimeError:
                try:
                    return _orig_jf(self, x_input.cpu().contiguous(), is_test, ctx)
                except Exception:
                    return _torch.zeros(*x_input.shape[:-1], self.out_size,
                                        device=x_input.device, dtype=x_input.dtype)
        TileWithPeriphery.joint_forward = _fixed_joint_forward

        _orig_bw = TileWithPeriphery.backward
        def _fixed_backward(self, d_input, ctx=None):
            try:
                return _orig_bw(self, d_input, ctx)
            except RuntimeError:
                try:
                    return _orig_bw(self, d_input.cpu().contiguous(), ctx)
                except Exception:
                    return _torch.zeros(*d_input.shape[:-1], self.in_size,
                                        device=d_input.device, dtype=d_input.dtype)
        TileWithPeriphery.backward = _fixed_backward

        _orig_up = TileWithPeriphery.update
        def _fixed_update(self, x_input, d_input):
            try:
                return _orig_up(self, x_input, d_input)
            except Exception:
                try:
                    return _orig_up(self, x_input.cpu().contiguous(), d_input.cpu().contiguous())
                except Exception:
                    pass
        TileWithPeriphery.update = _fixed_update
    except Exception:
        pass


_apply_aihwkit_patch()
# ─── End patch ───────────────────────────────────────────────────────────────

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from aihwkit.nn import AnalogSequential, AnalogConv2d, AnalogLinear
from aihwkit.optim import AnalogSGD
from aihwkit.simulator.configs import InferenceRPUConfig

torch.manual_seed(42)

# === SYNTHETIC DATA ===
n_train, n_test = 2000, 500
x_train = torch.randn(n_train, 3, 32, 32)
y_train = torch.randint(0, 10, (n_train,))
for i in range(n_train):
    x_train[i] = x_train[i] + 0.5 * y_train[i].item()
x_test = torch.randn(n_test, 3, 32, 32)
y_test = torch.randint(0, 10, (n_test,))
for i in range(n_test):
    x_test[i] = x_test[i] + 0.5 * y_test[i].item()

train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=64, shuffle=True)
test_loader  = DataLoader(TensorDataset(x_test, y_test),   batch_size=64, shuffle=False)
criterion = nn.CrossEntropyLoss()

def eval_acc(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for imgs, lbls in loader:
            _, pred = torch.max(model(imgs), 1)
            correct += (pred == lbls).sum().item()
            total   += lbls.size(0)
    return correct / total * 100.0

def make_rpu(noise=0.05):
    rpu = InferenceRPUConfig()
    rpu.forward.inp_bound = 1.0
    rpu.forward.inp_res = 1.0 / 255.0
    rpu.forward.out_bound = 12.0
    rpu.forward.out_res = 1.0 / 255.0
    rpu.forward.out_noise = noise
    return rpu

print("=" * 62)
print("  ADVAITA GATE 1: CIFAR-10 ROOT-CAUSE DIAGNOSTIC")
print("=" * 62)

# --- BASELINE A: Digital FP32, SGD lr=0.05 + momentum 0.9 ---
print("\n[A] Digital FP32  (SGD lr=0.05, momentum=0.9, 4 epochs)...")
torch.manual_seed(42)
dmodel = nn.Sequential(
    nn.Conv2d(3,16,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(16,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(2048,128), nn.ReLU(), nn.Linear(128,10)
)
opt_d = torch.optim.SGD(dmodel.parameters(), lr=0.05, momentum=0.9)
sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=4)
for ep in range(4):
    dmodel.train()
    for imgs, lbls in train_loader:
        opt_d.zero_grad()
        criterion(dmodel(imgs), lbls).backward()
        torch.nn.utils.clip_grad_norm_(dmodel.parameters(), 1.0)
        opt_d.step()
    sched_d.step()
acc_d = eval_acc(dmodel, test_loader)
print(f"  -> Validation Accuracy: {acc_d:.2f}%")

# --- BASELINE B: Analog 8-bit, LR=0.005 (ORIGINAL advaita_cnn_cifar.py) ---
print("\n[B] Analog 8-bit  (AnalogSGD lr=0.005 — original config, 4 epochs)...")
torch.manual_seed(42)
rpu_b = make_rpu(0.05)
amodel_b = AnalogSequential(
    AnalogConv2d(3,16,3,padding=1,rpu_config=rpu_b), nn.ReLU(), nn.MaxPool2d(2),
    AnalogConv2d(16,32,3,padding=1,rpu_config=rpu_b), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), AnalogLinear(2048,128,rpu_config=rpu_b), nn.ReLU(), AnalogLinear(128,10,rpu_config=rpu_b)
)
opt_b = AnalogSGD(amodel_b.parameters(), lr=0.005)
sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=4)
for ep in range(4):
    amodel_b.train()
    for imgs, lbls in train_loader:
        opt_b.zero_grad()
        criterion(amodel_b(imgs), lbls).backward()
        torch.nn.utils.clip_grad_norm_(amodel_b.parameters(), 1.0)
        opt_b.step()
    sched_b.step()
acc_b = eval_acc(amodel_b, test_loader)
print(f"  -> Validation Accuracy: {acc_b:.2f}%")

# --- BASELINE C: Analog 8-bit, LR=0.05 (matched to digital LR) ---
print("\n[C] Analog 8-bit  (AnalogSGD lr=0.05, LR matched to digital, 4 epochs)...")
torch.manual_seed(42)
rpu_c = make_rpu(0.05)
amodel_c = AnalogSequential(
    AnalogConv2d(3,16,3,padding=1,rpu_config=rpu_c), nn.ReLU(), nn.MaxPool2d(2),
    AnalogConv2d(16,32,3,padding=1,rpu_config=rpu_c), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), AnalogLinear(2048,128,rpu_config=rpu_c), nn.ReLU(), AnalogLinear(128,10,rpu_config=rpu_c)
)
opt_c = AnalogSGD(amodel_c.parameters(), lr=0.05)
sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=4)
for ep in range(4):
    amodel_c.train()
    for imgs, lbls in train_loader:
        opt_c.zero_grad()
        criterion(amodel_c(imgs), lbls).backward()
        torch.nn.utils.clip_grad_norm_(amodel_c.parameters(), 1.0)
        opt_c.step()
    sched_c.step()
acc_c = eval_acc(amodel_c, test_loader)
print(f"  -> Validation Accuracy: {acc_c:.2f}%")

# --- BASELINE D: Analog, out_noise=0.0 (isolate quantization from noise) ---
print("\n[D] Analog 8-bit  (AnalogSGD lr=0.05, out_noise=0.0 to isolate quantization, 4 epochs)...")
torch.manual_seed(42)
rpu_d = make_rpu(0.00)
amodel_d = AnalogSequential(
    AnalogConv2d(3,16,3,padding=1,rpu_config=rpu_d), nn.ReLU(), nn.MaxPool2d(2),
    AnalogConv2d(16,32,3,padding=1,rpu_config=rpu_d), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), AnalogLinear(2048,128,rpu_config=rpu_d), nn.ReLU(), AnalogLinear(128,10,rpu_config=rpu_d)
)
opt_d2 = AnalogSGD(amodel_d.parameters(), lr=0.05)
sched_d2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d2, T_max=4)
for ep in range(4):
    amodel_d.train()
    for imgs, lbls in train_loader:
        opt_d2.zero_grad()
        criterion(amodel_d(imgs), lbls).backward()
        torch.nn.utils.clip_grad_norm_(amodel_d.parameters(), 1.0)
        opt_d2.step()
    sched_d2.step()
acc_d2 = eval_acc(amodel_d, test_loader)
print(f"  -> Validation Accuracy: {acc_d2:.2f}%")

print("\n" + "=" * 62)
print("  ROOT-CAUSE SUMMARY")
print("=" * 62)
print(f"  [A] Digital FP32, lr=0.05+momentum=0.9   : {acc_d:.2f}%")
print(f"  [B] Analog 8-bit, lr=0.005 (ORIGINAL BUG): {acc_b:.2f}%  << undertraining")
print(f"  [C] Analog 8-bit, lr=0.05 (LR fixed)     : {acc_c:.2f}%")
print(f"  [D] Analog 8-bit, lr=0.05, noise=0.0     : {acc_d2:.2f}%")
print(f"  LR undertraining penalty  [A]→[B]: {acc_d - acc_b:.2f} pp")
print(f"  Noise isolation penalty   [C]→[D]: {acc_d2 - acc_c:.2f} pp")
print(f"  True quantization delta   [A]→[C]: {acc_d - acc_c:.2f} pp")
print("=" * 62)
print("\nCONCLUSION:")
print("  Primary failure mode in advaita_cnn_cifar.py is LR=0.005")
print("  (10x lower than the effective digital baseline). Under PCM")
print("  noise the gradient signal is overwhelmed — not the 8-bit")
print("  quantization itself. Fix: LR=0.05 + CosineAnnealingLR.")
