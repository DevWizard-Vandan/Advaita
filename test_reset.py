import torch
from aihwkit.simulator.configs import SingleRPUConfig
from aihwkit.simulator.configs.devices import ConstantStepDevice
from aihwkit.nn.modules.linear import AnalogLinear

# Let's override or test AnalogLinear without calling reset_parameters if needed, or inspect get_weights
rpu_config = SingleRPUConfig(device=ConstantStepDevice())

print("Creating SingleRPUConfig tile_module_class...")
tile_class = rpu_config.get_default_tile_module_class(20, 10)
print("tile_module_class:", tile_class)

analog_mod = tile_class(20, 10, rpu_config, True)
print("analog_mod created:", analog_mod)
print("analog_mod.get_weights():", analog_mod.get_weights())

w, b = analog_mod.get_weights()
print("w shape:", w.shape, "b shape:", b.shape if b is not None else None)

try:
    analog_mod.set_weights(w, b)
    print("analog_mod.set_weights(w, b) SUCCESS!")
except Exception as e:
    print("analog_mod.set_weights(w, b) FAILED:", e)
