import torch
from aihwkit.nn import AnalogLinear
from aihwkit.simulator.configs import SingleRPUConfig, InferenceRPUConfig
from aihwkit.simulator.configs.devices import ConstantStepDevice, IdealDevice

print("=== Test AIHWKit AnalogLinear Configurations ===")

# Test 1: InferenceRPUConfig
try:
    print("Test 1: InferenceRPUConfig()")
    l1 = AnalogLinear(10, 20, rpu_config=InferenceRPUConfig())
    x = torch.randn(4, 10)
    out1 = l1(x)
    print("Test 1 PASSED! Output shape:", out1.shape)
except Exception as e:
    print("Test 1 FAILED:", e)

# Test 2: SingleRPUConfig with IdealDevice
try:
    print("\nTest 2: SingleRPUConfig(device=IdealDevice())")
    l2 = AnalogLinear(10, 20, rpu_config=SingleRPUConfig(device=IdealDevice()))
    x = torch.randn(4, 10)
    out2 = l2(x)
    print("Test 2 PASSED! Output shape:", out2.shape)
except Exception as e:
    print("Test 2 FAILED:", e)

# Test 3: SingleRPUConfig with ConstantStepDevice & digital_bias=True
try:
    print("\nTest 3: ConstantStepDevice with digital_bias=True")
    cfg3 = SingleRPUConfig(device=ConstantStepDevice())
    cfg3.mapping.digital_bias = True
    l3 = AnalogLinear(10, 20, rpu_config=cfg3)
    x = torch.randn(4, 10)
    out3 = l3(x)
    print("Test 3 PASSED! Output shape:", out3.shape)
except Exception as e:
    print("Test 3 FAILED:", e)

# Test 4: SingleRPUConfig with ConstantStepDevice & digital_bias=False
try:
    print("\nTest 4: ConstantStepDevice with digital_bias=False")
    cfg4 = SingleRPUConfig(device=ConstantStepDevice())
    cfg4.mapping.digital_bias = False
    l4 = AnalogLinear(10, 20, rpu_config=cfg4)
    x = torch.randn(4, 10)
    out4 = l4(x)
    print("Test 4 PASSED! Output shape:", out4.shape)
except Exception as e:
    print("Test 4 FAILED:", e)

# Test 5: Default AnalogLinear(10, 20)
try:
    print("\nTest 5: Default AnalogLinear(10, 20)")
    l5 = AnalogLinear(10, 20)
    x = torch.randn(4, 10)
    out5 = l5(x)
    print("Test 5 PASSED! Output shape:", out5.shape)
except Exception as e:
    print("Test 5 FAILED:", e)
