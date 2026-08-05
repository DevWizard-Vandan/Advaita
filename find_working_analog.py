import torch
import torch.nn as nn
from aihwkit.nn import AnalogLinear, AnalogSequential
from aihwkit.simulator.configs import SingleRPUConfig, InferenceRPUConfig
from aihwkit.simulator.configs.devices import ConstantStepDevice, IdealDevice, SoftBoundsDevice

configs = [
    ("Default (No rpu_config)", None),
    ("SingleRPUConfig()", SingleRPUConfig()),
    ("SingleRPUConfig(ConstantStepDevice())", SingleRPUConfig(device=ConstantStepDevice())),
    ("SingleRPUConfig(IdealDevice())", SingleRPUConfig(device=IdealDevice())),
    ("SingleRPUConfig(SoftBoundsDevice())", SingleRPUConfig(device=SoftBoundsDevice())),
    ("InferenceRPUConfig()", InferenceRPUConfig()),
]

for name, cfg in configs:
    print(f"\n--- Testing: {name} ---")
    try:
        if cfg is None:
            layer = AnalogLinear(10, 20)
        else:
            layer = AnalogLinear(10, 20, rpu_config=cfg)
        
        x = torch.randn(4, 10)
        y = layer(x)
        print(f"SUCCESS! Input shape: {x.shape} -> Output shape: {y.shape}")
    except Exception as e:
        print(f"FAILED with error: {e}")
