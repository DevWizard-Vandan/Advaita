import torch
from aihwkit.simulator.configs import SingleRPUConfig
from aihwkit.simulator.configs.devices import ConstantStepDevice

rpu_config = SingleRPUConfig(device=ConstantStepDevice())
# tile_class(out_size, in_size, rpu_config) vs tile_class(in_size, out_size, rpu_config)
t1 = rpu_config.tile_class(20, 10, rpu_config)
print("t1 (20, 10) created:", t1)
print("t1.get_weights():", [x.shape if hasattr(x, 'shape') else x for x in t1.get_weights()])

w_20_10 = torch.randn(20, 10, dtype=torch.float32)
try:
    t1.set_weights(w_20_10)
    print("t1.set_weights(20, 10) SUCCESS!")
except Exception as e:
    print("t1.set_weights(20, 10) FAILED:", e)
