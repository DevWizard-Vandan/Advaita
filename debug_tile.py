import torch
from aihwkit.nn import AnalogLinear
from aihwkit.simulator.configs import SingleRPUConfig
from aihwkit.simulator.configs.devices import ConstantStepDevice

# Create tile directly to inspect C++ RPUSimulator
rpu_config = SingleRPUConfig(device=ConstantStepDevice())
tile = rpu_config.tile_class(10, 20, rpu_config)
print("Tile created:", tile)
print("Tile type:", type(tile))

# Inspect tile get_weights
try:
    weights = tile.get_weights()
    print("tile.get_weights() shape:", weights.shape, "dtype:", weights.dtype)
except Exception as e:
    print("get_weights failed:", e)

# Test setting weights with different shapes & dtypes
t_20_10_f32 = torch.randn(20, 10, dtype=torch.float32)
t_10_20_f32 = torch.randn(10, 20, dtype=torch.float32)
t_20_10_f64 = torch.randn(20, 10, dtype=torch.float64)
t_10_20_f64 = torch.randn(10, 20, dtype=torch.float64)

for name, t in [
    ("20x10 float32", t_20_10_f32),
    ("10x20 float32", t_10_20_f32),
    ("20x10 float64", t_20_10_f64),
    ("10x20 float64", t_10_20_f64),
]:
    try:
        tile.set_weights(t)
        print(f"tile.set_weights({name}) SUCCESS!")
    except Exception as e:
        print(f"tile.set_weights({name}) FAILED:", e)
