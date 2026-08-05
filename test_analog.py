import torch
from aihwkit.nn import AnalogLinear
from aihwkit.simulator.configs import SingleRPUConfig
from aihwkit.simulator.configs.devices import ConstantStepDevice

rpu_config = SingleRPUConfig(device=ConstantStepDevice())
try:
    l = AnalogLinear(10, 20, rpu_config=rpu_config)
    print("AnalogLinear(10, 20) created successfully:", l)
except Exception as e:
    print("Error with AnalogLinear(10, 20):", e)

try:
    l2 = AnalogLinear(10, 20, bias=False, rpu_config=rpu_config)
    print("AnalogLinear(10, 20, bias=False) created successfully:", l2)
except Exception as e:
    print("Error with bias=False:", e)
