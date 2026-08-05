import torch
import torch.nn as nn
from aihwkit.nn import AnalogLinear
from aihwkit.simulator.configs import SingleRPUConfig
from aihwkit.simulator.configs.devices import ConstantStepDevice
from aihwkit.simulator.tiles.periphery import TileWithPeriphery

# Patch set_weights to handle C++ simulator shape expectations
_orig_set_weights = TileWithPeriphery.set_weights

def _patched_set_weights(self, weight, bias=None, *args, **kwargs):
    # Ensure weight is formatted correctly for C++ tile
    if hasattr(weight, 'shape') and weight.shape != (self.out_size, self.in_size):
        weight = weight.T
    return _orig_set_weights(self, weight, bias=bias, *args, **kwargs)

TileWithPeriphery.set_weights = _patched_set_weights

print("=== Testing Patched AnalogLinear ===")
rpu_config = SingleRPUConfig(device=ConstantStepDevice())

class AnalogNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.std_linear = nn.Linear(10, 10)
        self.fc1 = AnalogLinear(10, 20, rpu_config=rpu_config)
        self.fc2 = AnalogLinear(20, 5, rpu_config=rpu_config)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.std_linear(x)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

try:
    model = AnalogNet()
    dummy_input = torch.randn(4, 10)
    output = model(dummy_input)
    print("SUCCESS! Dummy Input Shape :", dummy_input.shape)
    print("SUCCESS! Output Shape      :", output.shape)
    print("SUCCESS! Forward Pass Output:\n", output)
except Exception as e:
    print("FAILED with error:", e)
