import torch
from aihwkit.simulator.configs import SingleRPUConfig
from aihwkit.simulator.configs.devices import ConstantStepDevice

rpu_config = SingleRPUConfig(device=ConstantStepDevice())
t1 = rpu_config.tile_class(20, 10, rpu_config)

w = torch.randn(20, 10, dtype=torch.float32)
b = torch.randn(20, dtype=torch.float32)

print("--- Test 1: t1.set_weights(w, b) ---")
try:
    t1.set_weights(w, b)
    print("Test 1 SUCCESS!")
except Exception as e:
    print("Test 1 FAILED:", e)

print("--- Test 2: t1.set_weights(w, None) ---")
try:
    t1.set_weights(w, None)
    print("Test 2 SUCCESS!")
except Exception as e:
    print("Test 2 FAILED:", e)

print("--- Test 3: t1.set_weights(w) ---")
try:
    t1.set_weights(w)
    print("Test 3 SUCCESS!")
except Exception as e:
    print("Test 3 FAILED:", e)
