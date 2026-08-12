import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import aihwkit
from aihwkit.nn import AnalogSequential, AnalogConv2d, AnalogLinear
from aihwkit.optim import AnalogSGD
from aihwkit.simulator.configs import InferenceRPUConfig

# 1. Dataset Setup (Matches advaita_cnn_cifar.py synthetic dataset)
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
epochs = 10
lr = 0.05

# -------------------------------------------------------------
# 2. DIGITAL FP32 BASELINE
# -------------------------------------------------------------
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
digital_opt = torch.optim.SGD(digital_model.parameters(), lr=lr, momentum=0.9)

for epoch in range(1, epochs + 1):
    digital_model.train()
    for x_b, y_b in train_loader:
        digital_opt.zero_grad()
        loss = criterion(digital_model(x_b), y_b)
        loss.backward()
        digital_opt.step()

digital_model.eval()
d_correct = 0
with torch.no_grad():
    for x_b, y_b in test_loader:
        preds = torch.argmax(digital_model(x_b), dim=1)
        d_correct += (preds == y_b).sum().item()

digital_acc = (d_correct / n_test) * 100.0

# -------------------------------------------------------------
# 3. NATIVE ANALOG MODEL (8-Bit Quantization + Noise Config)
# -------------------------------------------------------------
torch.manual_seed(42)
rpu_config = InferenceRPUConfig()
rpu_config.forward.inp_bound = 1.0
rpu_config.forward.inp_res = 1.0 / 255.0
rpu_config.forward.out_bound = 12.0
rpu_config.forward.out_res = 1.0 / 255.0
rpu_config.forward.out_noise = 0.05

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

analog_opt = AnalogSGD(analog_model.parameters(), lr=lr)

# Capture initial weight states
w_c1_init = analog_model[0].get_weights()[0].clone()
w_c2_init = analog_model[3].get_weights()[0].clone()
w_l1_init = analog_model[7].get_weights()[0].clone()
w_l2_init = analog_model[9].get_weights()[0].clone()

for epoch in range(1, epochs + 1):
    analog_model.train()
    epoch_loss = 0.0
    for x_b, y_b in train_loader:
        analog_opt.zero_grad()
        out = analog_model(x_b)
        loss = criterion(out, y_b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(analog_model.parameters(), 1.0)
        analog_opt.step()
        epoch_loss += loss.item() * len(x_b)
    
    avg_loss = epoch_loss / n_train
    print(f"Analog Epoch {epoch:02d}/{epochs:02d} | Train Loss: {avg_loss:.4f}")

analog_model.eval()
a_correct = 0
with torch.no_grad():
    for x_b, y_b in test_loader:
        preds = torch.argmax(analog_model(x_b), dim=1)
        a_correct += (preds == y_b).sum().item()

analog_acc = (a_correct / n_test) * 100.0

# Calculate layer-by-layer Delta W
w_c1_final = analog_model[0].get_weights()[0].clone()
w_c2_final = analog_model[3].get_weights()[0].clone()
w_l1_final = analog_model[7].get_weights()[0].clone()
w_l2_final = analog_model[9].get_weights()[0].clone()

dw_c1 = torch.norm(w_c1_final - w_c1_init).item()
dw_c2 = torch.norm(w_c2_final - w_c2_init).item()
dw_l1 = torch.norm(w_l1_final - w_l1_init).item()
dw_l2 = torch.norm(w_l2_final - w_l2_init).item()

# -------------------------------------------------------------
# 4. METRIC REPORTING
# -------------------------------------------------------------
print("\n========================================================")
print("             GATE 1B.4 CNN SUMMARY LOG                  ")
print("========================================================")
print(f"Digital Test Accuracy : {digital_acc:.2f}%")
print(f"Analog Test Accuracy  : {analog_acc:.2f}%")
print(f"Conv1 Delta W         : {dw_c1:.6f}")
print(f"Conv2 Delta W         : {dw_c2:.6f}")
print(f"Linear1 Delta W       : {dw_l1:.6f}")
print(f"Linear2 Delta W       : {dw_l2:.6f}")

if analog_acc > 70.0 and dw_c1 > 0.01:
    print("\nSTATUS: PASS (Native C++ backend resolved CNN accuracy failure)")
elif analog_acc > 25.0 and dw_c1 > 0.001:
    print("\nSTATUS: PARTIAL (CNN learned, but accuracy is noticeably below digital baseline)")
else:
    print("\nSTATUS: FAIL (CNN remains near random accuracy (~10-12%))")
