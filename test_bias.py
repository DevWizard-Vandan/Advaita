import torch
from aihwkit.nn import AnalogLinear
from aihwkit.simulator.configs import SingleRPUConfig
from aihwkit.simulator.configs.devices import ConstantStepDevice

print("--- Test 1: Default AnalogLinear(10, 20) ---")
try:
    l1 = AnalogLinear(10, 20)
    x = torch.randn(4, 10)
    out1 = l1(x)
    print("Success! Output shape:", out1.shape)
except Exception as e:
    print("Failed:", e)

print("\n--- Test 2: AnalogLinear(10, 20, bias=False) with RPUConfig ---")
try:
    rpu_cfg = SingleRPUConfig(device=ConstantStepDevice())
    l2 = AnalogLinear(10, 20, bias=False, rpu_config=rpu_cfg)
    x = torch.randn(4, 10)
    out2 = l2(x)
    print("Success! Output shape:", out2.shape)
except Exception as e:
    print("Failed:", e)

print("\n--- Test 3: AnalogLinear(10, 20, bias=True) with digital_bias=False ---")
try:
    rpu_cfg = SingleRPUConfig(device=ConstantStepDevice())
    rpu_cfg.mapping.digital_bias = False
    l3 = AnalogLinear(10, 20, bias=True, rpu_config=rpu_cfg)
    x = torch.randn(4, 10)
    out3 = l3(x)
    print("Success! Output shape:", out3.shape)
except Exception as e:
    print("Failed:", e)
