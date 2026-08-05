import torch
from aihwkit.simulator.configs import SingleRPUConfig
from aihwkit.simulator.configs.devices import ConstantStepDevice

rpu_config = SingleRPUConfig(device=ConstantStepDevice())

print("=== Creating tile_class(10, 20) (in_features=10, out_features=20) ===")
tile_class = rpu_config.get_default_tile_module_class(10, 20)
analog_mod = tile_class(10, 20, rpu_config, True)
print("analog_mod:", analog_mod)

w = torch.randn(20, 10)
b = torch.randn(20)

try:
    analog_mod.set_weights(w, b)
    print("SUCCESS! analog_mod.set_weights(w, b) with shape (20, 10) worked!")
    
    x = torch.randn(4, 10)
    out = analog_mod(x)
    print("SUCCESS! Forward pass input (4, 10) -> output shape:", out.shape)
except Exception as e:
    print("FAILED:", e)
