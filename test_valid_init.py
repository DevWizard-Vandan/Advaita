import torch
import torch.nn as nn
from aihwkit.nn import AnalogLinear
from aihwkit.simulator.configs import FloatingPointRPUConfig, SingleRPUConfig
from aihwkit.simulator.configs.devices import ConstantStepDevice, IdealDevice

print("--- FloatingPointRPUConfig ---")
try:
    l_fp = AnalogLinear(10, 20, rpu_config=FloatingPointRPUConfig())
    x = torch.randn(4, 10)
    out_fp = l_fp(x)
    print("FloatingPointRPUConfig SUCCESS! Output shape:", out_fp.shape)
except Exception as e:
    print("FloatingPointRPUConfig FAILED:", e)

print("\n--- SingleRPUConfig ---")
try:
    l_s = AnalogLinear(10, 20, rpu_config=SingleRPUConfig())
    x = torch.randn(4, 10)
    out_s = l_s(x)
    print("SingleRPUConfig SUCCESS! Output shape:", out_s.shape)
except Exception as e:
    print("SingleRPUConfig FAILED:", e)
