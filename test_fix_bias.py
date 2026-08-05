import torch
import torch.nn as nn
from aihwkit.nn import AnalogLinear
from aihwkit.simulator.configs import SingleRPUConfig
from aihwkit.simulator.configs.devices import ConstantStepDevice

rpu_config = SingleRPUConfig(device=ConstantStepDevice())

class CustomAnalogLinear(AnalogLinear):
    def __init__(self, in_features, out_features, bias=True, rpu_config=None):
        # We pass bias=False to base linear initialization or handle bias as Tensor
        super().__init__(in_features, out_features, bias=bias, rpu_config=rpu_config)

print("Testing CustomAnalogLinear(10, 20)...")
try:
    # If we initialize layer and then set weights with proper Tensors:
    layer = AnalogLinear(10, 20, rpu_config=rpu_config)
except Exception as e:
    print("Default init error:", e)

# Now let's try setting layer.analog_module.set_weights(weight_tensor, bias_tensor):
weight = torch.randn(20, 10)
bias_tensor = torch.zeros(20)

try:
    rpu_config = SingleRPUConfig(device=ConstantStepDevice())
    tile_class = rpu_config.get_default_tile_module_class(20, 10)
    analog_mod = tile_class(20, 10, rpu_config, bias=True)
    analog_mod.set_weights(weight, bias_tensor)
    print("SUCCESS! analog_mod.set_weights(weight, bias_tensor) worked!")
    
    x = torch.randn(4, 10)
    out = analog_mod(x)
    print("SUCCESS! Forward pass output shape:", out.shape)
except Exception as e:
    print("FAILED:", e)
