import torch
from aihwkit.simulator.configs import SingleRPUConfig
from aihwkit.simulator.configs.devices import ConstantStepDevice

rpu_config = SingleRPUConfig(device=ConstantStepDevice())

print("Testing C++ simulator_tile_class argument order...")

# Case A: simulator_tile_class(10, 20) -> (in_size=10, out_size=20)
sim_a = rpu_config.simulator_tile_class(10, 20, rpu_config)
print("sim_a:", sim_a)
w_20_10 = torch.randn(20, 10)
try:
    sim_a.set_weights(w_20_10)
    print("SUCCESS! sim_a.set_weights(20, 10) worked!")
except Exception as e:
    print("sim_a FAILED:", e)

# Case B: simulator_tile_class(20, 10) -> (out_size=20, in_size=10)
sim_b = rpu_config.simulator_tile_class(20, 10, rpu_config)
print("sim_b:", sim_b)
try:
    sim_b.set_weights(w_20_10)
    print("SUCCESS! sim_b.set_weights(20, 10) worked!")
except Exception as e:
    print("sim_b FAILED:", e)
