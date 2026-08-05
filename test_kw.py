import torch
from aihwkit.nn import AnalogLinear
from aihwkit.simulator.configs import SingleRPUConfig
from aihwkit.simulator.configs.devices import ConstantStepDevice

rpu_config = SingleRPUConfig(device=ConstantStepDevice())

print("Test A: AnalogLinear(in_features=10, out_features=20, rpu_config=rpu_config)")
try:
    l_a = AnalogLinear(in_features=10, out_features=20, rpu_config=rpu_config)
    x = torch.randn(4, 10)
    out_a = l_a(x)
    print("Test A SUCCESS! Output shape:", out_a.shape)
except Exception as e:
    print("Test A FAILED:", e)

print("\nTest B: AnalogLinear(out_features=20, in_features=10, rpu_config=rpu_config)")
try:
    l_b = AnalogLinear(out_features=20, in_features=10, rpu_config=rpu_config)
    x = torch.randn(4, 10)
    out_b = l_b(x)
    print("Test B SUCCESS! Output shape:", out_b.shape)
except Exception as e:
    print("Test B FAILED:", e)
