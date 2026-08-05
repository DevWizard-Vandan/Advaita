import torch
from aihwkit.simulator.configs import SingleRPUConfig
from aihwkit.simulator.configs.devices import ConstantStepDevice

rpu_config = SingleRPUConfig(device=ConstantStepDevice())
tile = rpu_config.tile_class(20, 10, rpu_config)
cpp_tile = tile.tile

w_20_10 = torch.randn(20, 10)
w_10_20_contig = w_20_10.T.contiguous()

print("w_10_20_contig shape:", w_10_20_contig.shape, "is_contiguous:", w_10_20_contig.is_contiguous())

try:
    cpp_tile.set_weights(w_10_20_contig)
    print("BINGO! cpp_tile.set_weights(w_10_20_contig) WORKED!")
except Exception as e:
    print("cpp_tile.set_weights(w_10_20_contig) FAILED:", e)
