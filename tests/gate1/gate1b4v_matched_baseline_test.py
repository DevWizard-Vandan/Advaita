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
lr_configs = [0.010, 0.020]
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

results = {}

total_runs = len(lr_configs) * len(seeds) * 2
run_idx = 0

print(f"Starting Gate 1B.4V Matched Comparison ({total_runs} Total Runs)...", flush=True)

for lr_val in lr_configs:
    d_key = f"digital_lr={lr_val}"
    a_key = f"analog_lr={lr_val}"
    results[d_key] = {"best": [], "final": []}
    results[a_key] = {"best": [], "final": []}

    for seed in seeds:
        train_loader, test_loader = get_dataset(seed)
        
        # --- DIGITAL MODEL ---
        run_idx += 1
        torch.manual_seed(seed)
        d_model = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1, bias=False),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1, bias=False),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(2048, 128, bias=False),
            nn.ReLU(),
            nn.Linear(128, 10, bias=False)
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
            if acc > d_best:
                d_best = acc
        
        d_final = eval_model(d_model, test_loader)
        results[d_key]["best"].append(d_best)
        results[d_key]["final"].append(d_final)
        print(f"[{run_idx:02d}/{total_runs:02d}] Digital (lr={lr_val}, seed {seed}): Best = {d_best:5.2f}%, Final = {d_final:5.2f}%", flush=True)

        # --- NATIVE ANALOG MODEL ---
        run_idx += 1
        torch.manual_seed(seed)
        rpu_config = InferenceRPUConfig()
        rpu_config.forward.inp_bound = 1.0
        rpu_config.forward.inp_res = 1.0 / 255.0
        rpu_config.forward.out_bound = 12.0
        rpu_config.forward.out_res = 1.0 / 255.0
        rpu_config.forward.out_noise = 0.05

        a_model = AnalogSequential(
            AnalogConv2d(3, 16, 3, padding=1, bias=False, rpu_config=rpu_config),
            nn.ReLU(),
            nn.MaxPool2d(2),
            AnalogConv2d(16, 32, 3, padding=1, bias=False, rpu_config=rpu_config),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            AnalogLinear(2048, 128, bias=False, rpu_config=rpu_config),
            nn.ReLU(),
            AnalogLinear(128, 10, bias=False, rpu_config=rpu_config)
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
            if acc > a_best:
                a_best = acc

        a_final = eval_model(a_model, test_loader)
        results[a_key]["best"].append(a_best)
        results[a_key]["final"].append(a_final)
        print(f"[{run_idx:02d}/{total_runs:02d}] Analog  (lr={lr_val}, seed {seed}): Best = {a_best:5.2f}%, Final = {a_final:5.2f}%", flush=True)

# -------------------------------------------------------------
# SUMMARY & RETENTION REPORT
# -------------------------------------------------------------
print("\n=========================================================================================", flush=True)
print("          GATE 1B.4V MATCHED MULTI-SEED DIGITAL VS. ANALOG COMPARISON SUMMARY           ", flush=True)
print("=========================================================================================", flush=True)
print("Regime / LR | Substrate | Best Acc (Mean ± Std) | Final Acc (Mean ± Std) | Accuracy Retention %", flush=True)
print("-----------------------------------------------------------------------------------------", flush=True)
for lr_val in lr_configs:
    d_info = results[f"digital_lr={lr_val}"]
    a_info = results[f"analog_lr={lr_val}"]
    
    d_b_m, d_b_s = np.mean(d_info["best"]), np.std(d_info["best"])
    d_f_m, d_f_s = np.mean(d_info["final"]), np.std(d_info["final"])
    
    a_b_m, a_b_s = np.mean(a_info["best"]), np.std(a_info["best"])
    a_f_m, a_f_s = np.mean(a_info["final"]), np.std(a_info["final"])
    
    ret_best = (a_b_m / d_b_m * 100.0) if d_b_m > 0 else 0.0
    
    print(f"lr={lr_val:5.3f}   | Digital   | {d_b_m:5.2f}% ± {d_b_s:4.2f}%       | {d_f_m:5.2f}% ± {d_f_s:4.2f}%       | Baseline", flush=True)
    print(f"lr={lr_val:5.3f}   | Analog    | {a_b_m:5.2f}% ± {a_b_s:4.2f}%       | {a_f_m:5.2f}% ± {a_f_s:4.2f}%       | {ret_best:6.2f}%", flush=True)
    print("-----------------------------------------------------------------------------------------", flush=True)
print("=========================================================================================", flush=True)
