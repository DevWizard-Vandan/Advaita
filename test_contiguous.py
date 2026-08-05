import torch
from aihwkit.simulator.configs import SingleRPUConfig
from aihwkit.simulator.configs.devices import ConstantStepDevice

rpu_config = SingleRPUConfig(device=ConstantStepDevice())

print("Testing AnalogTile set_weights with non-contiguous vs contiguous tensors...")
tile = rpu_config.tile_class(20, 10, rpu_config)

w = torch.randn(20, 10)
# Make a non-contiguous tensor (like via slicing/division/transpose)
w_non_contig = w.t().t() # or w[:, :]

print("Is w contiguous?", w.is_contiguous())
print("Is w_non_contig contiguous?", w_non_contig.is_contiguous())

try:
    tile.set_weights(w)
    print("Contiguous set_weights SUCCESS!")
except Exception as e:
    print("Contiguous set_weights FAILED:", e)
