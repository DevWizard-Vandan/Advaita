import sys
import os
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
import aihwkit_patch
import torch
import torch.nn as nn
from aihwkit.nn import AnalogLinear
try:
    from aihwkit.simulator.configs import InferenceRPUConfig
    rpu_config = InferenceRPUConfig()
    config_name = "InferenceRPUConfig (PCM/RRAM Noise & Drift Enabled)"
except Exception:
    from aihwkit.simulator.configs import SingleRPUConfig
    from aihwkit.simulator.configs.devices import ConstantStepDevice
    rpu_config = SingleRPUConfig(device=ConstantStepDevice())
    config_name = "SingleRPUConfig (Resistive Device Hardware Noise Enabled)"

def main():
    print("==================================================")
    print("   PROJECT ADVAITA: ANALOG vs DIGITAL BENCHMARK   ")
    print("==================================================")
    print(f"Hardware Simulation Config: {config_name}\n")
    
    # 1. Set seed for reproducibility
    torch.manual_seed(42)
    
    in_features = 128
    out_features = 64
    
    # 2. Create standard digital PyTorch linear layer [128, 64]
    digital_model = nn.Linear(in_features, out_features)
    
    # 3. Create analog AIHWKit linear layer [128, 64]
    analog_model = AnalogLinear(in_features, out_features, rpu_config=rpu_config)
    
    # 4. Explicitly copy weights and bias from Digital into Analog model for identical starting baseline
    analog_model.set_weights(digital_model.weight.data, digital_model.bias.data)
    
    # 5. Generate dummy input tensor of shape [1, 128]
    dummy_input = torch.randn(1, in_features)
    
    # 6. Forward pass through both models
    with torch.no_grad():
        digital_output = digital_model(dummy_input)
        analog_output = analog_model(dummy_input)
    
    # 7. Calculate absolute numerical error caused by simulated physics noise
    abs_diff = torch.abs(digital_output - analog_output)
    total_abs_error = torch.sum(abs_diff).item()
    mean_abs_error = torch.mean(abs_diff).item()
    max_abs_error = torch.max(abs_diff).item()
    
    print(f"Input Tensor Shape   : {dummy_input.shape}")
    print(f"Digital Output Shape: {digital_output.shape}")
    print(f"Analog Output Shape : {analog_output.shape}\n")
    
    print("--- Digital Model Output Slice (First 8 elements) ---")
    print([round(v, 6) for v in digital_output[0, :8].tolist()])
    
    print("\n--- Analog Model Output Slice (First 8 elements) ---")
    print([round(v, 6) for v in analog_output[0, :8].tolist()])
    
    print("\n--- Numerical Difference Slice (First 8 elements) ---")
    print([round(v, 6) for v in abs_diff[0, :8].tolist()])
    
    print("\n------------------- Error Metrics -------------------")
    print(f"Total Absolute Error (MAE Sum) : {total_abs_error:.6f}")
    print(f"Mean Absolute Error (MAE)     : {mean_abs_error:.6f}")
    print(f"Maximum Absolute Error        : {max_abs_error:.6f}")
    print("==================================================")

if __name__ == "__main__":
    main()
