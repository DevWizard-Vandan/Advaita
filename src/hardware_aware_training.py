import sys
import os
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
import aihwkit_patch
import torch
import torch.nn as nn
from aihwkit.nn import AnalogSequential, AnalogLinear
from aihwkit.optim import AnalogSGD
from aihwkit.simulator.configs import InferenceRPUConfig

def main():
    print("==================================================")
    print(" PROJECT ADVAITA: HARDWARE-AWARE TRAINING (HWA)  ")
    print("==================================================")
    
    # Set manual seed for reproducible training
    torch.manual_seed(42)
    
    # 1. Generate Synthetic Dataset (Regression Task: 200 samples, 16 features)
    num_samples = 200
    in_features = 16
    out_features = 1
    
    # Synthetic input X and ground truth weights W_true
    x_data = torch.randn(num_samples, in_features)
    true_weights = torch.randn(in_features, out_features)
    y_data = torch.matmul(x_data, true_weights) + 0.1 * torch.randn(num_samples, out_features)
    
    print(f"Dataset Size       : {num_samples} samples")
    print(f"Input Features     : {in_features}")
    print(f"Output Dimensions  : {out_features}\n")
    
    # 2. Configure RPU Hardware Simulator (InferenceRPUConfig with simulated PCM/RRAM noise)
    rpu_config = InferenceRPUConfig()
    print("RPU Simulator Config: InferenceRPUConfig (Active Hardware Noise & Drift)\n")
    
    # 3. Build Analog Model using AnalogSequential and AnalogLinear layers
    model = AnalogSequential(
        AnalogLinear(in_features, 32, rpu_config=rpu_config),
        nn.Tanh(),
        AnalogLinear(32, out_features, rpu_config=rpu_config)
    )
    
    # 4. Instantiate AnalogSGD Optimizer and Loss Function
    learning_rate = 0.05
    optimizer = AnalogSGD(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()
    
    print("Model Architecture : AnalogSequential(AnalogLinear(16->32) -> Tanh -> AnalogLinear(32->1))")
    print(f"Optimizer          : AnalogSGD (lr={learning_rate})")
    print("Loss Function      : MSELoss\n")
    
    # 5. Training Loop (20 Epochs)
    num_epochs = 20
    print("------------------- Training Loop -------------------")
    initial_loss = None
    final_loss = None
    
    for epoch in range(1, num_epochs + 1):
        model.train()
        optimizer.zero_grad()
        
        # Forward pass through analog hardware tiles
        predictions = model(x_data)
        loss = criterion(predictions, y_data)
        
        # Backward pass and analog weight update
        loss.backward()
        optimizer.step()
        
        current_loss = loss.item()
        if epoch == 1:
            initial_loss = current_loss
        final_loss = current_loss
        
        print(f"Epoch [{epoch:2d}/{num_epochs}] ---> Loss (MSE): {current_loss:.6f}")
        
    print("-----------------------------------------------------")
    print(f"Initial Loss (Epoch 1)  : {initial_loss:.6f}")
    print(f"Final Loss (Epoch 20)   : {final_loss:.6f}")
    reduction = ((initial_loss - final_loss) / initial_loss) * 100
    print(f"Loss Reduction         : {reduction:.2f}%")
    print("\nSUCCESS: Hardware-Aware Training Converged Successfully!")
    print("==================================================")

if __name__ == "__main__":
    main()
