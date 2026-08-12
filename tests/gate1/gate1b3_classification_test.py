import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset
import aihwkit
from aihwkit.nn import AnalogLinear, AnalogSequential
from aihwkit.optim import AnalogSGD
from aihwkit.simulator.configs import InferenceRPUConfig

# 1. Deterministic synthetic classification dataset (10 classes)
torch.manual_seed(42)
N_train, N_test = 800, 200
in_features, hidden_features, num_classes = 16, 32, 10

X_train = torch.randn(N_train, in_features)
y_train = torch.randint(0, num_classes, (N_train,))
for i in range(N_train):
    X_train[i] += 0.8 * y_train[i].item()

X_test = torch.randn(N_test, in_features)
y_test = torch.randint(0, num_classes, (N_test,))
for i in range(N_test):
    X_test[i] += 0.8 * y_test[i].item()

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)
test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=32, shuffle=False)

criterion = nn.CrossEntropyLoss()
epochs = 20
lr = 0.05

# -------------------------------------------------------------
# 2. DIGITAL MODEL BENCHMARK (FP32 PyTorch)
# -------------------------------------------------------------
torch.manual_seed(42)
digital_model = nn.Sequential(
    nn.Linear(in_features, hidden_features),
    nn.ReLU(),
    nn.Linear(hidden_features, num_classes)
)
digital_opt = torch.optim.SGD(digital_model.parameters(), lr=lr)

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

digital_test_acc = (d_correct / N_test) * 100.0

# -------------------------------------------------------------
# 3. NATIVE ANALOG MODEL (IBM AIHWKit)
# -------------------------------------------------------------
torch.manual_seed(42)
rpu_config = InferenceRPUConfig()

analog_model = AnalogSequential(
    AnalogLinear(in_features, hidden_features, rpu_config=rpu_config),
    nn.ReLU(),
    AnalogLinear(hidden_features, num_classes, rpu_config=rpu_config)
)
analog_opt = AnalogSGD(analog_model.parameters(), lr=lr)

# Capture initial weight state
w1_init = analog_model[0].get_weights()[0].clone()
w2_init = analog_model[2].get_weights()[0].clone()

for epoch in range(1, epochs + 1):
    analog_model.train()
    epoch_loss = 0.0
    for x_b, y_b in train_loader:
        analog_opt.zero_grad()
        out = analog_model(x_b)
        loss = criterion(out, y_b)
        loss.backward()
        analog_opt.step()
        epoch_loss += loss.item() * len(x_b)
    
    if epoch % 5 == 0 or epoch == 1:
        avg_train_loss = epoch_loss / N_train
        print(f"Analog Epoch {epoch:02d}/20 | Train Loss: {avg_train_loss:.4f}")

analog_model.eval()
a_correct = 0
with torch.no_grad():
    for x_b, y_b in test_loader:
        preds = torch.argmax(analog_model(x_b), dim=1)
        a_correct += (preds == y_b).sum().item()

analog_test_acc = (a_correct / N_test) * 100.0

# Capture final weight state & calculate Delta W
w1_final = analog_model[0].get_weights()[0].clone()
w2_final = analog_model[2].get_weights()[0].clone()

delta_w1 = torch.norm(w1_final - w1_init).item()
delta_w2 = torch.norm(w2_final - w2_init).item()

# -------------------------------------------------------------
# 4. REPORT COMPARISON METRICS
# -------------------------------------------------------------
print("\n========================================================")
print("             GATE 1B.3 COMPARISON SUMMARY               ")
print("========================================================")
print(f"Digital Test Accuracy : {digital_test_acc:.2f}%")
print(f"Analog Test Accuracy  : {analog_test_acc:.2f}%")
print(f"Analog Layer 1 Delta W: {delta_w1:.6f}")
print(f"Analog Layer 2 Delta W: {delta_w2:.6f}")

if analog_test_acc > 50.0 and delta_w1 > 0.01 and delta_w2 > 0.01:
    print("\nSTATUS: PASS (Multi-layer analog classification learned successfully)")
elif analog_test_acc > 25.0 and delta_w1 > 0.001:
    print("\nSTATUS: PARTIAL (Analog model learned, but accuracy is noticeably below digital)")
else:
    print("\nSTATUS: FAIL (Analog classification remained near random chance (~10%))")
