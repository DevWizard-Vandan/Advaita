import sys
import os
import torch
import torch.nn as nn

# Add src to sys.path for direct module import
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "src")))
import aihwkit_patch

from advaita_compiler import convert_to_analog

def main():
    print("=========================================================================")
    print("  PROJECT ADVAITA: ENTERPRISE AUTOMATED DIGITAL-TO-ANALOG COMPILER SDK  ")
    print("=========================================================================\n")
    
    # 1. Reproducibility
    torch.manual_seed(42)
    
    # 2. Construct a Vanilla Digital PyTorch Model
    print("--- 1. Original Conventional Digital PyTorch Architecture ---")
    digital_model = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2, 2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2, 2),
        nn.Flatten(),
        nn.Linear(32 * 8 * 8, 128),
        nn.ReLU(),
        nn.Linear(128, 10)
    )
    print(digital_model)
    print("\n-------------------------------------------------------------------------\n")
    
    # 3. Automatically Convert Digital Model to Physical Analog Crossbar Silicon Model
    print("--- 2. Executing Advaita SDK Compiler (`convert_to_analog`) ---")
    print("Quantization Settings: 8-Bit DAC Input, 8-Bit ADC Output, 0.05 PCM Readout Noise")
    
    analog_model = convert_to_analog(digital_model, adc_bits=8, dac_bits=8, noise_level=0.05)
    
    print("\n--- 3. Transformed Physical Analog In-Memory Computing Chip Model ---")
    print(analog_model)
    print("\n-------------------------------------------------------------------------\n")
    
    # 4. Forward Pass Verification on Dummy Input Tensor [1, 3, 32, 32]
    dummy_input = torch.randn(1, 3, 32, 32)
    
    digital_model.eval()
    analog_model.eval()
    
    with torch.no_grad():
        digital_output = digital_model(dummy_input)
        analog_output = analog_model(dummy_input)
        
    abs_diff = torch.abs(digital_output - analog_output)
    total_abs_error = torch.sum(abs_diff).item()
    mean_abs_error = torch.mean(abs_diff).item()
    
    print("--- 4. Conversion Inference Benchmarking ---")
    print(f"Input Shape          : {dummy_input.shape}")
    print(f"Digital Output Shape : {digital_output.shape}")
    print(f"Analog Output Shape  : {analog_output.shape}\n")
    
    print("Digital Output Slice (First 5 classes) :", [round(v, 6) for v in digital_output[0, :5].tolist()])
    print("Analog Output Slice (First 5 classes)  :", [round(v, 6) for v in analog_output[0, :5].tolist()])
    print("Absolute Error Slice (First 5 classes) :", [round(v, 6) for v in abs_diff[0, :5].tolist()])
    
    print(f"\nMean Absolute Error (MAE) : {mean_abs_error:.6f}")
    print(f"Total Absolute Error      : {total_abs_error:.6f}")
    print("\n-------------------------------------------------------------------------")
    print("SUCCESS: Conventional PyTorch Model automatically compiled into Analog AIMC IP!")
    print("=========================================================================")

if __name__ == "__main__":
    main()
