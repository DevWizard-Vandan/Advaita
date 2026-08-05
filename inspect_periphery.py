import torch
from aihwkit.nn import AnalogLinear

l = AnalogLinear(10, 20, bias=False)
print("l.weight.shape:", l.weight.shape)
print("l.analog_module:", type(l.analog_module))
try:
    print("Tile type:", type(l.analog_module.tile))
    print("Tile get_weights():", l.analog_module.tile.get_weights().shape)
except Exception as e:
    print("Tile inspect error:", e)

try:
    l.analog_module.set_weights(l.weight.T)
    print("set_weights with transposed weight (10, 20) SUCCESS!")
except Exception as e:
    print("set_weights with transposed weight (10, 20) FAILED:", e)

try:
    l.analog_module.set_weights(l.weight)
    print("set_weights with standard weight (20, 10) SUCCESS!")
except Exception as e:
    print("set_weights with standard weight (20, 10) FAILED:", e)
