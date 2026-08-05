import torch
import torch.nn as nn
from aihwkit.nn import AnalogLinear
from aihwkit.simulator.configs import SingleRPUConfig
from aihwkit.simulator.configs.devices import ConstantStepDevice
from aihwkit.simulator.tiles.periphery import TileWithPeriphery

_orig_set_weights = TileWithPeriphery.set_weights

def _patched_set_weights(self, weight, bias=None, *args, **kwargs):
    print(f"DEBUG set_weights called with weight shape={getattr(weight, 'shape', None)}, bias={bias}")
    print(f"TileWithPeriphery out_size={self.out_size}, in_size={self.in_size}")
    print(f"self.tile: {self.tile}")
    try:
        res = _orig_set_weights(self, weight, bias=bias, *args, **kwargs)
        print("set_weights internal call SUCCESS")
        return res
    except Exception as e:
        print("set_weights internal call EXCEPTION:", e)
        raise e

TileWithPeriphery.set_weights = _patched_set_weights

rpu_config = SingleRPUConfig(device=ConstantStepDevice())
try:
    print("Instantiating AnalogLinear(10, 20)...")
    l = AnalogLinear(10, 20, rpu_config=rpu_config)
    print("Instantiated successfully!")
except Exception as e:
    print("Instantiation FAILED:", e)
