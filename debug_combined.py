import torch
import torch.nn as nn
from aihwkit.nn import AnalogLinear
from aihwkit.simulator.configs import SingleRPUConfig
from aihwkit.simulator.configs.devices import ConstantStepDevice
from aihwkit.simulator.tiles.periphery import TileWithPeriphery

rpu_config = SingleRPUConfig(device=ConstantStepDevice())
tile_module_class = rpu_config.get_default_tile_module_class(20, 10)
peri = tile_module_class(20, 10, rpu_config, True)

w = torch.randn(20, 10)
b = torch.randn(20)

print("peri.out_size:", peri.out_size, "peri.in_size:", peri.in_size)
print("peri.analog_bias:", peri.analog_bias, "peri.digital_bias:", peri.digital_bias)

combined = peri._combine_weights(w, None)
print("combined_weights shape after _combine_weights:", combined.shape)

scaled = peri.apply_weight_scaling(combined, None)
print("scaled shape after apply_weight_scaling:", scaled.shape, "dtype:", scaled.dtype, "is_contiguous:", scaled.is_contiguous())

try:
    print("Calling peri.tile.set_weights(scaled)...")
    peri.tile.set_weights(scaled)
    print("peri.tile.set_weights(scaled) SUCCESS!")
except Exception as e:
    print("peri.tile.set_weights(scaled) FAILED:", e)
