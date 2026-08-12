#!/usr/bin/env python3
"""
Gate 1B — Native Analog Training Validation
Strict Rules:
- NO patches or shims (no aihwkit_patch, no try/except C++ error catching)
- Minimal architecture: Single AnalogLinear(4, 1) layer on synthetic regression (N=200, in=4, out=1)
- Weight instrumentation: Log initial/final weights and delta W norm ||W_final - W_initial||_2
"""
import torch
import torch.nn as nn
from aihwkit.nn import AnalogLinear
from aihwkit.optim import AnalogSGD
from aihwkit.simulator.configs import InferenceRPUConfig

def main():
    print("================================================================")
    print("        GATE 1B: NATIVE ANALOG TRAINING VALIDATION TEST         ")
    print("================================================================")
    print("Config: Pure AIHWKit without aihwkit_patch or error fallbacks")
    
    torch.manual_seed(42)

    # 1. Synthetic Regression Dataset (N=200, in=4, out=1)
    num_samples = 200
    in_features = 4
    out_features = 1

    x_data = torch.randn(num_samples, in_features)
    true_w = torch.tensor([[1.5], [-2.0], [0.8], [0.5]])
    y_data = torch.matmul(x_data, true_w) + 0.05 * torch.randn(num_samples, out_features)

    # 2. Configure RPU & Layer
    rpu_config = InferenceRPUConfig()
    model = AnalogLinear(in_features, out_features, bias=False, rpu_config=rpu_config)

    # 3. Instrument Initial Weights
    # AnalogLinear weights via get_weights() returns tuple (weights, bias) or weights matrix
    initial_w_tuple = model.get_weights()
    initial_w = initial_w_tuple[0].clone().detach() if isinstance(initial_w_tuple, tuple) else initial_w_tuple.clone().detach()
    print(f"\nInitial Weights (shape {initial_w.shape}):\n{initial_w}")

    # 4. Setup Optimizer and Loss
    lr = 0.05
    optimizer = AnalogSGD(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    num_epochs = 20
    initial_loss = None
    final_loss = None

    print("\n--- Starting Native Training Loop (20 Epochs) ---")
    for epoch in range(1, num_epochs + 1):
        model.train()
        optimizer.zero_grad()

        output = model(x_data)
        loss = criterion(output, y_data)

        loss.backward()
        optimizer.step()

        loss_val = loss.item()
        if epoch == 1:
            initial_loss = loss_val
        final_loss = loss_val

        print(f"Epoch [{epoch:2d}/{num_epochs}] ---> Loss (MSE): {loss_val:.6f}")

    # 5. Instrument Final Weights and Delta W
    final_w_tuple = model.get_weights()
    final_w = final_w_tuple[0].clone().detach() if isinstance(final_w_tuple, tuple) else final_w_tuple.clone().detach()
    print(f"\nFinal Weights (shape {final_w.shape}):\n{final_w}")

    delta_w = final_w - initial_w
    delta_w_norm = torch.norm(delta_w, p=2).item()
    loss_reduction_pct = ((initial_loss - final_loss) / initial_loss) * 100.0

    print("\n================================================================")
    print("                    GATE 1B METRIC SUMMARY                      ")
    print("================================================================")
    print(f"Initial Loss (Epoch 1) : {initial_loss:.6f}")
    print(f"Final Loss (Epoch 20)  : {final_loss:.6f}")
    print(f"Loss Reduction         : {loss_reduction_pct:.2f}%")
    print(f"Delta W Norm (||ΔW||_2): {delta_w_norm:.6f}")
    print("----------------------------------------------------------------")

    # Evaluation against Gate 1B Acceptance Criteria
    if loss_reduction_pct > 50.0 and delta_w_norm > 0.001:
        verdict = "PASS"
        reason = "Loss decreased >50% AND ||ΔW||_2 > 0.001."
    elif loss_reduction_pct < 5.0 or delta_w_norm < 1e-6:
        verdict = "FAIL"
        reason = "Loss reduction <5% OR ||ΔW||_2 ≈ 0.0."
    else:
        verdict = "INCONCLUSIVE"
        reason = "Partial progress, does not strictly satisfy PASS or FAIL threshold."

    print(f"STATUS VERDICT: {verdict}")
    print(f"Reason        : {reason}")
    print("================================================================")

if __name__ == "__main__":
    main()
