import torch
from aihwkit.simulator.configs import SingleRPUConfig
from aihwkit.simulator.configs.devices import ConstantStepDevice

rpu_config = SingleRPUConfig(device=ConstantStepDevice())
tile = rpu_config.tile_class(20, 10, rpu_config)
cpp_tile = tile.tile

# Create a plain C-contiguous float32 Tensor
w = torch.zeros(20, 10, dtype=torch.float32)

print("w dim:", w.dim())
print("w sizes:", w.size(0), w.size(1))
print("w type:", type(w))

# Let's test calling cpp_tile.set_weights(w)
try:
    cpp_tile.set_weights(w)
    print("SUCCESS: cpp_tile.set_weights(zeros) WORKED!")
except Exception as e:
    print("FAILED on zeros:", e)
