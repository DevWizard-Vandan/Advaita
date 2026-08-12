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
lr_list = [0.005, 0.010, 0.020]
clip_list = [None, 1.0, 5.0]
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

# -------------------------------------------------------------
# MULTI-SEED EXPERIMENT LOOP WITH LIVE PROGRESS
# -------------------------------------------------------------
results = {}
total_runs = len(lr_list) * len(clip_list) * len(seeds)
run_idx = 0

print(f"Starting Gate 1B.4U Multi-Seed Sprint ({total_runs} Total Runs)...", flush=True)

for lr_val in lr_list:
    for clip_val in clip_list:
        cfg_key = f"lr={lr_val}_clip={clip_val}"
        results[cfg_key] = {"best_accs": [], "final_accs": []}
        
        for seed in seeds:
            run_idx += 1
            train_loader, test_loader = get_dataset(seed)
            torch.manual_seed(seed)
            
            rpu_config = InferenceRPUConfig()
            rpu_config.forward.inp_bound = 1.0
            rpu_config.forward.inp_res = 1.0 / 255.0
            rpu_config.forward.out_bound = 12.0
            rpu_config.forward.out_res = 1.0 / 255.0
            rpu_config.forward.out_noise = 0.05

            model = AnalogSequential(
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

            opt = AnalogSGD(model.parameters(), lr=lr_val)

            best_acc = 0.0
            for epoch in range(1, epochs + 1):
                model.train()
                for x_b, y_b in train_loader:
                    opt.zero_grad()
                    out = model(x_b)
                    loss = criterion(out, y_b)
                    loss.backward()
                    if clip_val is not None:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_val)
                    opt.step()

                acc = eval_model(model, test_loader)
                if acc > best_acc:
                    best_acc = acc

            final_acc = eval_model(model, test_loader)
            results[cfg_key]["best_accs"].append(best_acc)
            results[cfg_key]["final_accs"].append(final_acc)
            print(f"[{run_idx:02d}/{total_runs:02d}] {cfg_key} (seed {seed}): Best = {best_acc:5.2f}%, Final = {final_acc:5.2f}%", flush=True)

# -------------------------------------------------------------
# SUMMARY TABLE
# -------------------------------------------------------------
print("\n=========================================================================================", flush=True)
print("              GATE 1B.4U MULTI-SEED STATISTICAL VALIDATION SUMMARY                       ", flush=True)
print("=========================================================================================", flush=True)
print("Configuration        | Best Acc (Mean ± Std) | Final Acc (Mean ± Std)", flush=True)
print("-----------------------------------------------------------------------------------------", flush=True)
for cfg_key, data in results.items():
    b_mean, b_std = np.mean(data["best_accs"]), np.std(data["best_accs"])
    f_mean, f_std = np.mean(data["final_accs"]), np.std(data["final_accs"])
    print(f"{cfg_key:20s} | {b_mean:5.2f}% ± {b_std:4.2f}%       | {f_mean:5.2f}% ± {f_std:4.2f}%", flush=True)
print("=========================================================================================", flush=True)
