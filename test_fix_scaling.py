import torch
import torch.nn as nn
from aihwkit.nn import AnalogLinear
from aihwkit.simulator.configs import SingleRPUConfig
from aihwkit.simulator.configs.devices import ConstantStepDevice

# Disable weight scaling in mapping parameter to prevent 0-scale division issue!
rpu_config = SingleRPUConfig(device=ConstantStepDevice())
rpu_config.mapping.weight_scaling_columnwise = False
rpu_config.mapping.weight_scaling_omega = 0.0

print("Testing AnalogLinear with weight_scaling_columnwise=False...")
try:
    l1 = AnalogLinear(10, 20, rpu_config=rpu_config)
    l2 = AnalogLinear(20, 5, rpu_config=rpu_config)
    
    x = torch.randn(4, 10)
    out = l2(torch.relu(l1(x)))
    print("SUCCESS! Analog linear model output shape:", out.shape)
    print("Forward pass output:\n", out)
except Exception as e:
    print("FAILED:", e)
