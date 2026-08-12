import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset
import aihwkit
from aihwkit.nn import AnalogLinear, AnalogSequential
from aihwkit.optim import AnalogSGD
from aihwkit.simulator.configs import InferenceRPUConfig

# 1. Easily Separable Synthetic Dataset (10 Gaussian Clusters, >90% Baseline Target)
torch.manual_seed(42)
N_train, N_test = 1000, 300
in_features, hidden_features, num_classes = 16, 32, 10

# Generate distinct cluster centers for each class
cluster_centers = torch.randn(num_classes, in_features) * 3.5

X_train_list, y_train_list = [], []
for c in range(num_classes):
    samples = torch.randn(N_train // num_classes, in_features) * 0.8 + cluster_centers[c]
    labels = torch.full((N_train // num_classes,), c, dtype=torch.long)
    X_train_list.append(samples)
    y_train_list.append(labels)

X_train = torch.cat(X_train_list, dim=0)
y_train = torch.cat(y_train_list, dim=0)

X_test_list, y_test_list = [], []
for c in range(num_classes):
    samples = torch.randn(N_test // num_classes, in_features) * 0.8 + cluster_centers[c]
    labels = torch.full((N_test // num_classes,), c, dtype=torch.long)
    X_test_list.append(samples)
    y_test_list.append(labels)

X_test = torch.cat(X_test_list, dim=0)
y_test = torch.cat(y_test_list, dim=0)

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)
test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=32, shuffle=False)

criterion = nn.CrossEntropyLoss()
epochs = 25
lr = 0.05

# -------------------------------------------------------------
# 2. DIGITAL MODEL (FP32 PyTorch)
# -------------------------------------------------------------
torch.manual_seed(42)
digital_model = nn.Sequential(
    nn.Linear(in_features, hidden_features, bias=False),
    nn.ReLU(),
    nn.Linear(hidden_features, num_classes, bias=False)
)

# Store initial weights for exact transfer
d_w1_init = digital_model[0].weight.data.clone()
d_w2_init = digital_model[2].weight.data.clone()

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

digital_acc = (d_correct / N_test) * 100.0

# -------------------------------------------------------------
# 3. NATIVE ANALOG MODEL (AIHWKit with Initial Weight Parity)
# -------------------------------------------------------------
rpu_config = InferenceRPUConfig()

analog_model = AnalogSequential(
    AnalogLinear(in_features, hidden_features, bias=False, rpu_config=rpu_config),
    nn.ReLU(),
    AnalogLinear(hidden_features, num_classes, bias=False, rpu_config=rpu_config)
)

# Force exact initial weights from digital model into analog crossbar tiles
analog_model[0].set_weights(d_w1_init)
analog_model[2].set_weights(d_w2_init)

a_w1_init = analog_model[0].get_weights()[0].clone()
a_w2_init = analog_model[2].get_weights()[0].clone()

analog_opt = AnalogSGD(analog_model.parameters(), lr=lr)

for epoch in range(1, epochs + 1):
    analog_model.train()
    for x_b, y_b in train_loader:
        analog_opt.zero_grad()
        loss = criterion(analog_model(x_b), y_b)
        loss.backward()
        analog_opt.step()

analog_model.eval()
a_correct = 0
with torch.no_grad():
    for x_b, y_b in test_loader:
        preds = torch.argmax(analog_model(x_b), dim=1)
        a_correct += (preds == y_b).sum().item()

analog_acc = (a_correct / N_test) * 100.0

a_w1_final = analog_model[0].get_weights()[0].clone()
a_w2_final = analog_model[2].get_weights()[0].clone()

delta_w1 = torch.norm(a_w1_final - a_w1_init).item()
delta_w2 = torch.norm(a_w2_final - a_w2_init).item()
retention = (analog_acc / digital_acc) * 100.0 if digital_acc > 0 else 0.0

# -------------------------------------------------------------
# 4. REPORT METRICS
# -------------------------------------------------------------
print("\n========================================================")
print("          GATE 1B.3R HIGH-FIDELITY SUMMARY              ")
print("========================================================")
print(f"Digital Test Accuracy : {digital_acc:.2f}%")
print(f"Analog Test Accuracy  : {analog_acc:.2f}%")
print(f"Accuracy Retention    : {retention:.2f}%")
print(f"Analog Layer 1 Delta W: {delta_w1:.6f}")
print(f"Analog Layer 2 Delta W: {delta_w2:.6f}")

if digital_acc >= 85.0 and retention >= 90.0:
    print("\nSTATUS: PASS (High-accuracy baseline established with >90% analog retention)")
elif digital_acc >= 85.0 and retention < 90.0:
    print("\nSTATUS: PARTIAL (Digital converged, but analog degradation is significant)")
else:
    print("\nSTATUS: INCONCLUSIVE (Digital baseline failed to reach 85%+ target)")
