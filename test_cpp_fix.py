import torch
from aihwkit.simulator.configs import SingleRPUConfig
from aihwkit.simulator.configs.devices import ConstantStepDevice

rpu_config = SingleRPUConfig(device=ConstantStepDevice())

print("=== Creating AnalogTile(10, 20) (in_size=10, out_size=20) ===")
# AnalogTile(out_size, in_size) -> what if we pass in_size=10, out_size=20?
tile_10_20 = rpu_config.tile_class(10, 20, rpu_config)
print("tile_10_20:", tile_10_20)

w_20_10 = torch.randn(20, 10)
try:
    tile_10_20.set_weights(w_20_10)
    print("SUCCESS! tile_10_20.set_weights(20, 10) WORKED PERFECTLY!")
except Exception as e:
    print("tile_10_20 set_weights FAILED:", e)

w_10_20 = torch.randn(10, 20)
try:
    tile_10_20.set_weights(w_10_20)
    print("SUCCESS! tile_10_20.set_weights(10, 20) WORKED PERFECTLY!")
except Exception as e:
    print("tile_10_20 set_weights (10, 20) FAILED:", e)
