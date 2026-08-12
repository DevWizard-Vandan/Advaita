import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import aihwkit
from aihwkit.nn import AnalogSequential, AnalogConv2d, AnalogLinear
from aihwkit.optim import AnalogSGD
from aihwkit.simulator.configs import InferenceRPUConfig

# 1. Dataset Setup (Matches Gate 1B.4S)
torch.manual_seed(42)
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

criterion = nn.CrossEntropyLoss()
epochs = 20
lr_list = [0.001, 0.003, 0.005, 0.01, 0.02, 0.03, 0.05]

def eval_model(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x_b, y_b in loader:
            preds = torch.argmax(model(x_b), dim=1)
            correct += (preds == y_b).sum().item()
            total += y_b.size(0)
    return (correct / total) * 100.0

def get_grad_norm(model):
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    return total_norm ** 0.5

# -------------------------------------------------------------
# DIGITAL SGD SWEEP
# -------------------------------------------------------------
digital_results = {}
for lr_val in lr_list:
    torch.manual_seed(42)
    model = nn.Sequential(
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
    opt = torch.optim.SGD(model.parameters(), lr=lr_val)
    best_acc, best_ep = 0.0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for x_b, y_b in train_loader:
            opt.zero_grad()
            loss = criterion(model(x_b), y_b)
            loss.backward()
            opt.step()
        acc = eval_model(model, test_loader)
        if acc > best_acc:
            best_acc, best_ep = acc, epoch
    
    final_acc = eval_model(model, test_loader)
    digital_results[lr_val] = {"best_acc": best_acc, "best_ep": best_ep, "final_acc": final_acc}

# -------------------------------------------------------------
# NATIVE ANALOG SGD SWEEP
# -------------------------------------------------------------
analog_results = {}
for lr_val in lr_list:
    torch.manual_seed(42)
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
    best_acc, best_ep = 0.0, 0
    peak_grad, final_grad = 0.0, 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        for x_b, y_b in train_loader:
            opt.zero_grad()
            out = model(x_b)
            loss = criterion(out, y_b)
            loss.backward()
            grad_norm = get_grad_norm(model)
            if grad_norm > peak_grad:
                peak_grad = grad_norm
            final_grad = grad_norm
            opt.step()

        acc = eval_model(model, test_loader)
        if acc > best_acc:
            best_acc, best_ep = acc, epoch

    final_acc = eval_model(model, test_loader)
    analog_results[lr_val] = {
        "best_acc": best_acc, "best_ep": best_ep, "final_acc": final_acc,
        "peak_grad": peak_grad, "final_grad": final_grad
    }

# -------------------------------------------------------------
# REPORTING
# -------------------------------------------------------------
print("\n=========================================================================================")
print("                   GATE 1B.4T LEARNING RATE SWEEP MATRIX SUMMARY                        ")
print("=========================================================================================")
print("LR Value | Digital Best (Ep) | Analog Best (Ep) | Retention % | Peak Grad Norm | Final Acc (Dig vs Ana)")
print("-----------------------------------------------------------------------------------------")
for lr_val in lr_list:
    d_info = digital_results[lr_val]
    a_info = analog_results[lr_val]
    retention = (a_info["best_acc"] / d_info["best_acc"] * 100.0) if d_info["best_acc"] > 0 else 0.0
    print(f"{lr_val:6.3f}   | {d_info['best_acc']:5.2f}% (Ep {d_info['best_ep']:2d})  | {a_info['best_acc']:5.2f}% (Ep {a_info['best_ep']:2d})  | {retention:6.2f}%    | {a_info['peak_grad']:8.2f}      | {d_info['final_acc']:5.2f}% vs {a_info['final_acc']:5.2f}%")
print("=========================================================================================")
