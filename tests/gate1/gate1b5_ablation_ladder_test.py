import torch
torch.set_num_threads(4)

import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import sys
import aihwkit
from aihwkit.nn import AnalogSequential, AnalogConv2d, AnalogLinear
from aihwkit.optim import AnalogSGD
from aihwkit.simulator.configs import InferenceRPUConfig

seeds = [42, 123, 999]
lr_val = 0.010
clip_val = 1.0
epochs = 20

def get_dataset(seed):
    torch.manual_seed(seed)
    n_train, n_test = 2000, 500
    x_train = torch.randn(n_train, 3, 32, 32)
    y_train = torch.randint(0, 10, (n_train,))
    for i in range(n_train):
        x_train[i] += 0.5 * y_train[i].item()

    x_test = torch.randn(n_test, 3, 32, 32)
    y_test = torch.randint(0, 10, (n_test,))
    for i in range(n_test):
        x_test[i] += 0.5 * y_test[i].item()

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=64, shuffle=True)
    test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=64, shuffle=False)
    return train_loader, test_loader

def eval_model(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x_b, y_b in loader:
            preds = torch.argmax(model(x_b), dim=1)
            correct += (preds == y_b).sum().item()
            total += y_b.size(0)
    return (correct / total) * 100.0

criterion = nn.CrossEntropyLoss()

tiers = ["Tier 1: FP32 Digital Control",
         "Tier 2: 8-Bit Quantization (Noise=0.00)",
         "Tier 3: 8-Bit Quantization (Noise=0.01)",
         "Tier 4: 8-Bit Quantization (Noise=0.05)",
         "Tier 5: 10-Bit ADC / 8-Bit DAC (Noise=0.05)"]

results = {t: {"best": [], "final": []} for t in tiers}
total_runs = len(seeds) * len(tiers)
run_idx = 0

print(f"Starting Gate 1B.5 Hardware Degradation Ablation Sprint ({total_runs} Total Runs)...", flush=True)

for seed in seeds:
    train_loader, test_loader = get_dataset(seed)

    # --- TIER 1: DIGITAL FP32 CONTROL ---
    run_idx += 1
    torch.manual_seed(seed)
    d_model = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1, bias=False), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1, bias=False), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(2048, 128, bias=False), nn.ReLU(), nn.Linear(128, 10, bias=False)
    )
    d_opt = torch.optim.SGD(d_model.parameters(), lr=lr_val)
    d_best = 0.0
    for ep in range(1, epochs + 1):
        d_model.train()
        for x_b, y_b in train_loader:
            d_opt.zero_grad()
            loss = criterion(d_model(x_b), y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(d_model.parameters(), clip_val)
            d_opt.step()
        acc = eval_model(d_model, test_loader)
        if acc > d_best: d_best = acc
    d_final = eval_model(d_model, test_loader)
    results["Tier 1: FP32 Digital Control"]["best"].append(d_best)
    results["Tier 1: FP32 Digital Control"]["final"].append(d_final)
    print(f"[{run_idx:02d}/{total_runs:02d}] Tier 1 (seed {seed}): Best = {d_best:5.2f}%, Final = {d_final:5.2f}%", flush=True)

    # --- HELPER FOR ANALOG TIERS ---
    def run_analog_tier(tier_label, in_res, out_res, out_noise):
        global run_idx
        run_idx += 1
        torch.manual_seed(seed)
        rpu = InferenceRPUConfig()
        rpu.forward.inp_bound = 1.0
        rpu.forward.inp_res = in_res
        rpu.forward.out_bound = 12.0
        rpu.forward.out_res = out_res
        rpu.forward.out_noise = out_noise

        a_model = AnalogSequential(
            AnalogConv2d(3, 16, 3, padding=1, bias=False, rpu_config=rpu), nn.ReLU(), nn.MaxPool2d(2),
            AnalogConv2d(16, 32, 3, padding=1, bias=False, rpu_config=rpu), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), AnalogLinear(2048, 128, bias=False, rpu_config=rpu), nn.ReLU(), AnalogLinear(128, 10, bias=False, rpu_config=rpu)
        )
        a_opt = AnalogSGD(a_model.parameters(), lr=lr_val)
        a_best = 0.0
        for ep in range(1, epochs + 1):
            a_model.train()
            for x_b, y_b in train_loader:
                a_opt.zero_grad()
                out = a_model(x_b)
                loss = criterion(out, y_b)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(a_model.parameters(), clip_val)
                a_opt.step()
            acc = eval_model(a_model, test_loader)
            if acc > a_best: a_best = acc
        a_final = eval_model(a_model, test_loader)
        results[tier_label]["best"].append(a_best)
        results[tier_label]["final"].append(a_final)
        print(f"[{run_idx:02d}/{total_runs:02d}] {tier_label[:20]} (seed {seed}): Best = {a_best:5.2f}%, Final = {a_final:5.2f}%", flush=True)

    # Tier 2: 8-Bit Quant, Noise=0.0
    run_analog_tier("Tier 2: 8-Bit Quantization (Noise=0.00)", 1/255.0, 1/255.0, 0.00)
    # Tier 3: 8-Bit Quant, Noise=0.01
    run_analog_tier("Tier 3: 8-Bit Quantization (Noise=0.01)", 1/255.0, 1/255.0, 0.01)
    # Tier 4: 8-Bit Quant, Noise=0.05
    run_analog_tier("Tier 4: 8-Bit Quantization (Noise=0.05)", 1/255.0, 1/255.0, 0.05)
    # Tier 5: 10-Bit ADC (1/1023), 8-Bit DAC (1/255), Noise=0.05
    run_analog_tier("Tier 5: 10-Bit ADC / 8-Bit DAC (Noise=0.05)", 1/255.0, 1/1023.0, 0.05)

# -------------------------------------------------------------
# SUMMARY TABLE
# -------------------------------------------------------------
print("\n=========================================================================================", flush=True)
print("             GATE 1B.5 HARDWARE DEGRADATION ABLATION LADDER SUMMARY                      ", flush=True)
print("=========================================================================================", flush=True)
print("Ablation Tier                             | Best Acc (Mean ± Std) | Accuracy Retention %", flush=True)
print("-----------------------------------------------------------------------------------------", flush=True)
base_d_acc = np.mean(results["Tier 1: FP32 Digital Control"]["best"])
for tier in tiers:
    b_m, b_s = np.mean(results[tier]["best"]), np.std(results[tier]["best"])
    ret = (b_m / base_d_acc * 100.0) if base_d_acc > 0 else 0.0
    print(f"{tier:41s} | {b_m:5.2f}% ± {b_s:4.2f}%       | {ret:6.2f}%", flush=True)
print("=========================================================================================", flush=True)
