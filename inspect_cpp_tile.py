import inspect
from aihwkit.simulator.configs import SingleRPUConfig
from aihwkit.simulator.configs.devices import ConstantStepDevice

rpu_config = SingleRPUConfig(device=ConstantStepDevice())
tile = rpu_config.tile_class(20, 10, rpu_config)

cpp_tile = tile.tile
print("cpp_tile type:", type(cpp_tile))
print("cpp_tile attributes/methods:", [x for x in dir(cpp_tile) if not x.startswith('__')])

# Check get_weights on cpp_tile directly
cpp_w = cpp_tile.get_weights()
print("cpp_tile.get_weights() shape:", cpp_w.shape if hasattr(cpp_w, 'shape') else cpp_w)

# Try set_weights on cpp_tile directly with cpp_w
try:
    cpp_tile.set_weights(cpp_w)
    print("SUCCESS! cpp_tile.set_weights(cpp_tile.get_weights()) worked!")
except Exception as e:
    print("cpp_tile.set_weights(cpp_w) FAILED:", e)

# Try set_weights on cpp_tile directly with transposed cpp_w
try:
    cpp_tile.set_weights(cpp_w.T)
    print("SUCCESS! cpp_tile.set_weights(cpp_w.T) worked!")
except Exception as e:
    print("cpp_tile.set_weights(cpp_w.T) FAILED:", e)
