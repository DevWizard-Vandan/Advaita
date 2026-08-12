import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset
import aihwkit
from aihwkit.nn import AnalogLinear
from aihwkit.optim import AnalogSGD
from aihwkit.simulator.configs import InferenceRPUConfig

# 1. Deterministic synthetic regression data (y = X @ W_true.T)
torch.manual_seed(42)
N, in_features, out_features = 200, 4, 2
X = torch.randn(N, in_features)
W_true = torch.tensor([[1.5, -2.0, 0.5, 3.0], [-1.0, 2.5, -1.5, 0.0]])
Y = X @ W_true.T

dataset = TensorDataset(X, Y)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

# 2. Instantiate Native AnalogLinear layer
rpu_config = InferenceRPUConfig()
model = AnalogLinear(in_features, out_features, bias=False, rpu_config=rpu_config)

# 3. Setup AnalogSGD Optimizer
optimizer = AnalogSGD(model.parameters(), lr=0.1)

# 4. Measure initial state
with torch.no_grad():
    initial_pred = model(X)
    initial_loss = nn.MSELoss()(initial_pred, Y).item()
    initial_weights = model.get_weights()[0].clone()
    initial_weight_norm = torch.norm(initial_weights).item()

print(f"Initial MSE Loss     : {initial_loss:.6f}")
print(f"Initial Weight Norm  : {initial_weight_norm:.6f}")

# 5. Native Training Loop
criterion = nn.MSELoss()
for epoch in range(1, 21):
    model.train()
    epoch_loss = 0.0
    for x_batch, y_batch in loader:
        optimizer.zero_grad()
        pred = model(x_batch)
        loss = criterion(pred, y_batch)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item() * len(x_batch)
    
    avg_loss = epoch_loss / N
    if epoch % 5 == 0 or epoch == 1:
        print(f"Epoch {epoch:02d}/20 | Loss: {avg_loss:.6f}")

# 6. Measure final state & Weight Delta
with torch.no_grad():
    final_pred = model(X)
    final_loss = criterion(final_pred, Y).item()
    final_weights = model.get_weights()[0].clone()
    final_weight_norm = torch.norm(final_weights).item()
    delta_w = torch.norm(final_weights - initial_weights).item()

print("\n--- FINAL METRICS ---")
print(f"Final MSE Loss       : {final_loss:.6f}")
print(f"Final Weight Norm    : {final_weight_norm:.6f}")
print(f"Delta W (Norm Shift) : {delta_w:.6f}")

# 7. Evaluate Gate 1B.2 Criteria
loss_reduction_pct = ((initial_loss - final_loss) / initial_loss) * 100.0
print(f"Loss Reduction       : {loss_reduction_pct:.2f}%")

if delta_w > 0.01 and loss_reduction_pct > 30.0:
    print("\nSTATUS: PASS (AnalogSGD executed natively, weights shifted, loss decreased)")
elif delta_w > 0.001 and loss_reduction_pct > 0.0:
    print("\nSTATUS: PARTIAL (Weights changed, but convergence was weak)")
elif delta_w <= 0.001:
    print("\nSTATUS: FAIL (Weights remained essentially unchanged)")
else:
    print("\nSTATUS: FAIL (Loss did not improve)")
