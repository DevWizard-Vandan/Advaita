import torch
from aihwkit.simulator.configs import SingleRPUConfig
from aihwkit.simulator.configs.devices import ConstantStepDevice
from aihwkit.simulator.parameters.enums import RPUDataType

print("=== Testing Data Types for set_weights ===")
rpu_config = SingleRPUConfig(device=ConstantStepDevice())

print("rpu_config.rpu_data_type:", getattr(rpu_config, 'rpu_data_type', None))

tile = rpu_config.tile_class(20, 10, rpu_config)
cpp_tile = tile.tile

dtypes = [torch.float32, torch.float64, torch.float16, torch.int32, torch.int64]

for dt in dtypes:
    w20_10 = torch.randn(20, 10).to(dt)
    try:
        cpp_tile.set_weights(w20_10)
        print(f"SUCCESS with {dt} shape (20, 10)!")
    except Exception as e:
        print(f"FAILED with {dt} shape (20, 10): {e}")
        
    w10_20 = torch.randn(10, 20).to(dt)
    try:
        cpp_tile.set_weights(w10_20)
        print(f"SUCCESS with {dt} shape (10, 20)!")
    except Exception as e:
        print(f"FAILED with {dt} shape (10, 20): {e}")
