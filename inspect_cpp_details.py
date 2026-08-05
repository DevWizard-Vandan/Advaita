import torch
from aihwkit.simulator.configs import SingleRPUConfig
from aihwkit.simulator.configs.devices import ConstantStepDevice

rpu_config = SingleRPUConfig(device=ConstantStepDevice())
tile = rpu_config.tile_class(20, 10, rpu_config)

cpp_tile = tile.tile
print("cpp_tile.get_x_size():", cpp_tile.get_x_size())
print("cpp_tile.get_d_size():", cpp_tile.get_d_size())

cpp_w = cpp_tile.get_weights()
print("cpp_w type:", type(cpp_w))
print("cpp_w shape:", cpp_w.shape)
print("cpp_w dtype:", cpp_w.dtype)
print("cpp_w device:", cpp_w.device)
print("cpp_w is_contiguous:", cpp_w.is_contiguous())

# What if we pass cpp_w.clone().detach() or float64 or double or C-contiguous?
try:
    cpp_tile.set_weights(cpp_w.clone())
    print("set_weights(clone) SUCCESS!")
except Exception as e:
    print("set_weights(clone) FAILED:", e)

try:
    cpp_tile.set_weights(cpp_w.double())
    print("set_weights(double) SUCCESS!")
except Exception as e:
    print("set_weights(double) FAILED:", e)

try:
    cpp_tile.set_weights(cpp_w.float())
    print("set_weights(float) SUCCESS!")
except Exception as e:
    print("set_weights(float) FAILED:", e)

try:
    # Try passing a numpy array if pybind accepts numpy
    cpp_tile.set_weights(cpp_w.numpy())
    print("set_weights(numpy) SUCCESS!")
except Exception as e:
    print("set_weights(numpy) FAILED:", e)
