import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import aihwkit
from aihwkit.nn import AnalogSequential, AnalogConv2d, AnalogLinear
from aihwkit.optim import AnalogSGD
from aihwkit.simulator.configs import InferenceRPUConfig

# 1. Dataset Setup (Same synthetic 3x32x32 dataset)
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
# CONFIG A: DIGITAL FP32 BASELINE (FIXED OPTIMIZER)
# -------------------------------------------------------------
print("\n--- Running Config A: Digital FP32 Baseline ---")
torch.manual_seed(42)
digital_model = nn.Sequential(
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
# Using standard Adam optimizer to ensure stable digital convergence
digital_opt = torch.optim.Adam(digital_model.parameters(), lr=0.001)

d_best_acc = 0.0
d_best_epoch = 0
for epoch in range(1, epochs + 1):
    digital_model.train()
    for x_b, y_b in train_loader:
        digital_opt.zero_grad()
        loss = criterion(digital_model(x_b), y_b)
        loss.backward()
        digital_opt.step()
    
    acc = eval_model(digital_model, test_loader)
    if acc > d_best_acc:
        d_best_acc = acc
        d_best_epoch = epoch

print(f"Digital Baseline | Best Acc: {d_best_acc:.2f}% (Epoch {d_best_epoch})")

# -------------------------------------------------------------
# HELPER TO RUN ANALOG CONFIGURATIONS
# -------------------------------------------------------------
def run_analog_experiment(config_name, out_noise, use_scheduler):
    print(f"\n--- Running {config_name} ---")
    torch.manual_seed(42)
    rpu_config = InferenceRPUConfig()
    rpu_config.forward.inp_bound = 1.0
    rpu_config.forward.inp_res = 1.0 / 255.0
    rpu_config.forward.out_bound = 12.0
    rpu_config.forward.out_res = 1.0 / 255.0
    rpu_config.forward.out_noise = out_noise

    analog_model = AnalogSequential(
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

    analog_opt = AnalogSGD(analog_model.parameters(), lr=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(analog_opt, T_max=epochs, eta_min=0.001) if use_scheduler else None

    w_c1_init = analog_model[0].get_weights()[0].clone()
    w_c2_init = analog_model[3].get_weights()[0].clone()
    w_l1_init = analog_model[7].get_weights()[0].clone()
    w_l2_init = analog_model[9].get_weights()[0].clone()

    best_acc = 0.0
    best_epoch = 0
    best_loss = 999.0

    for epoch in range(1, epochs + 1):
        analog_model.train()
        epoch_loss = 0.0
        last_grad_norm = 0.0
        for x_b, y_b in train_loader:
            analog_opt.zero_grad()
            out = analog_model(x_b)
            loss = criterion(out, y_b)
            loss.backward()
            last_grad_norm = get_grad_norm(analog_model)
            torch.nn.utils.clip_grad_norm_(analog_model.parameters(), 1.0)
            analog_opt.step()
            epoch_loss += loss.item() * len(x_b)
        
        if scheduler:
            scheduler.step()

        avg_loss = epoch_loss / n_train
        acc = eval_model(analog_model, test_loader)
        
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch
            best_loss = avg_loss

        if epoch % 5 == 0 or epoch == 1 or epoch == 7:
            print(f"Epoch {epoch:02d}/{epochs:02d} | Loss: {avg_loss:.4f} | Test Acc: {acc:.2f}% | Grad Norm: {last_grad_norm:.2f}")

    dw_c1 = torch.norm(analog_model[0].get_weights()[0] - w_c1_init).item()
    dw_c2 = torch.norm(analog_model[3].get_weights()[0] - w_c2_init).item()
    dw_l1 = torch.norm(analog_model[7].get_weights()[0] - w_l1_init).item()
    dw_l2 = torch.norm(analog_model[9].get_weights()[0] - w_l2_init).item()

    return {
        "best_acc": best_acc,
        "best_epoch": best_epoch,
        "best_loss": best_loss,
        "dw_c1": dw_c1, "dw_c2": dw_c2, "dw_l1": dw_l1, "dw_l2": dw_l2
    }

# -------------------------------------------------------------
# RUN EXPERIMENT MATRIX
# -------------------------------------------------------------
res_b = run_analog_experiment("Config B: Analog (Noise=0.0, No Sched)", out_noise=0.0, use_scheduler=False)
res_c = run_analog_experiment("Config C: Analog (Noise=0.05, No Sched)", out_noise=0.05, use_scheduler=False)
res_d = run_analog_experiment("Config D: Analog (Noise=0.05 + CosineLR)", out_noise=0.05, use_scheduler=True)

# -------------------------------------------------------------
# SUMMARY TABLE
# -------------------------------------------------------------
print("\n=========================================================================")
print("                   GATE 1B.4R STABILITY MATRIX SUMMARY                   ")
print("=========================================================================")
print(f"Config A (Digital FP32 Adam)          : Best Acc = {d_best_acc:.2f}% (Epoch {d_best_epoch})")
print(f"Config B (Analog 8-Bit, Noise=0.0)    : Best Acc = {res_b['best_acc']:.2f}% (Epoch {res_b['best_epoch']}, Loss = {res_b['best_loss']:.4f})")
print(f"Config C (Analog 8-Bit, Noise=0.05)   : Best Acc = {res_c['best_acc']:.2f}% (Epoch {res_c['best_epoch']}, Loss = {res_c['best_loss']:.4f})")
print(f"Config D (Analog 8-Bit + CosineLR)    : Best Acc = {res_d['best_acc']:.2f}% (Epoch {res_d['best_epoch']}, Loss = {res_d['best_loss']:.4f})")
print("-------------------------------------------------------------------------")
print(f"Config D Layer Shifts: Conv1={res_d['dw_c1']:.4f}, Conv2={res_d['dw_c2']:.4f}, Lin1={res_d['dw_l1']:.4f}, Lin2={res_d['dw_l2']:.4f}")

retention_d = (res_d['best_acc'] / d_best_acc) * 100.0 if d_best_acc > 0 else 0.0
print(f"Accuracy Retention (Config D / Config A): {retention_d:.2f}%")

if d_best_acc >= 75.0 and retention_d >= 80.0:
    print("\nSTATUS: PASS (Valid digital baseline established and analog CNN stabilized)")
elif d_best_acc >= 75.0 and retention_d < 80.0:
    print("\nSTATUS: PARTIAL (Valid digital baseline established, but analog retention is < 80%)")
else:
    print("\nSTATUS: INCONCLUSIVE (Digital baseline requires further hyperparameter tuning)")
