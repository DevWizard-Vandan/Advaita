import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import aihwkit
from aihwkit.nn import AnalogSequential, AnalogConv2d, AnalogLinear
from aihwkit.optim import AnalogSGD
from aihwkit.simulator.configs import InferenceRPUConfig

# 1. Dataset Setup (Matches Gate 1B.4R)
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
# DIGITAL SGD CONTROL BASELINES
# -------------------------------------------------------------
def run_digital_sgd(lr_val):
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
    best_acc, best_epoch = 0.0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for x_b, y_b in train_loader:
            opt.zero_grad()
            loss = criterion(model(x_b), y_b)
            loss.backward()
            opt.step()
        acc = eval_model(model, test_loader)
        if acc > best_acc:
            best_acc, best_epoch = acc, epoch
    return best_acc, best_epoch

dig_acc_05, dig_ep_05 = run_digital_sgd(0.05)
dig_acc_01, dig_ep_01 = run_digital_sgd(0.01)

# -------------------------------------------------------------
# ANALOG 2x2 STABILITY EXPERIMENT MATRIX
# -------------------------------------------------------------
def run_analog_matrix_exp(label, lr_val, clip_norm):
    print(f"\n--- Running {label} ---")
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

    w_c1_init = model[0].get_weights()[0].clone()
    w_c2_init = model[3].get_weights()[0].clone()
    w_l1_init = model[7].get_weights()[0].clone()
    w_l2_init = model[9].get_weights()[0].clone()

    best_acc, best_epoch, best_loss = 0.0, 0, 999.0
    peak_grad, final_grad = 0.0, 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        last_grad_norm = 0.0
        for x_b, y_b in train_loader:
            opt.zero_grad()
            out = model(x_b)
            loss = criterion(out, y_b)
            loss.backward()
            last_grad_norm = get_grad_norm(model)
            if clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            opt.step()
            epoch_loss += loss.item() * len(x_b)

        if last_grad_norm > peak_grad:
            peak_grad = last_grad_norm
        final_grad = last_grad_norm

        avg_loss = epoch_loss / n_train
        acc = eval_model(model, test_loader)

        if acc > best_acc:
            best_acc, best_epoch, best_loss = acc, epoch, avg_loss

        if epoch % 5 == 0 or epoch == 1 or epoch == 7:
            print(f"Epoch {epoch:02d}/{epochs:02d} | Loss: {avg_loss:.4f} | Test Acc: {acc:.2f}% | Grad Norm: {last_grad_norm:.2f}")

    dw_c1 = torch.norm(model[0].get_weights()[0] - w_c1_init).item()
    dw_c2 = torch.norm(model[3].get_weights()[0] - w_c2_init).item()
    dw_l1 = torch.norm(model[7].get_weights()[0] - w_l1_init).item()
    dw_l2 = torch.norm(model[9].get_weights()[0] - w_l2_init).item()

    return {
        "best_acc": best_acc, "best_epoch": best_epoch, "best_loss": best_loss,
        "peak_grad": peak_grad, "final_grad": final_grad,
        "dw_c1": dw_c1, "dw_c2": dw_c2, "dw_l1": dw_l1, "dw_l2": dw_l2
    }

m_05_noclip = run_analog_matrix_exp("Matrix 1: Analog lr=0.05, Clip=None", lr_val=0.05, clip_norm=None)
m_05_clip1  = run_analog_matrix_exp("Matrix 2: Analog lr=0.05, Clip=1.0",  lr_val=0.05, clip_norm=1.0)
m_01_noclip = run_analog_matrix_exp("Matrix 3: Analog lr=0.01, Clip=None", lr_val=0.01, clip_norm=None)
m_01_clip1  = run_analog_matrix_exp("Matrix 4: Analog lr=0.01, Clip=1.0",  lr_val=0.01, clip_norm=1.0)

print("\n=========================================================================")
print("                   GATE 1B.4S FAIR MATRIX SUMMARY                        ")
print("=========================================================================")
print(f"Digital Control (SGD lr=0.05)         : Best Acc = {dig_acc_05:.2f}% (Epoch {dig_ep_05})")
print(f"Digital Control (SGD lr=0.01)         : Best Acc = {dig_acc_01:.2f}% (Epoch {dig_ep_01})")
print("-------------------------------------------------------------------------")
print(f"Matrix 1 (lr=0.05, Clip=None)        : Best Acc = {m_05_noclip['best_acc']:.2f}% (Ep {m_05_noclip['best_epoch']}) | Peak Grad = {m_05_noclip['peak_grad']:.1f}")
print(f"Matrix 2 (lr=0.05, Clip=1.0)         : Best Acc = {m_05_clip1['best_acc']:.2f}% (Ep {m_05_clip1['best_epoch']}) | Peak Grad = {m_05_clip1['peak_grad']:.1f}")
print(f"Matrix 3 (lr=0.01, Clip=None)        : Best Acc = {m_01_noclip['best_acc']:.2f}% (Ep {m_01_noclip['best_epoch']}) | Peak Grad = {m_01_noclip['peak_grad']:.1f}")
print(f"Matrix 4 (lr=0.01, Clip=1.0)         : Best Acc = {m_01_clip1['best_acc']:.2f}% (Ep {m_01_clip1['best_epoch']}) | Peak Grad = {m_01_clip1['peak_grad']:.1f}")
print("=========================================================================")

# Additional detail print for layer shifts of best performer
best_matrix = max([
    ("Matrix 1", m_05_noclip),
    ("Matrix 2", m_05_clip1),
    ("Matrix 3", m_01_noclip),
    ("Matrix 4", m_01_clip1)
], key=lambda x: x[1]['best_acc'])

print(f"\nBest Performing Matrix Configuration: {best_matrix[0]}")
print(f"Layer Shifts: Conv1={best_matrix[1]['dw_c1']:.4f}, Conv2={best_matrix[1]['dw_c2']:.4f}, Lin1={best_matrix[1]['dw_l1']:.4f}, Lin2={best_matrix[1]['dw_l2']:.4f}")
