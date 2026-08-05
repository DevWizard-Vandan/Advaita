import aihwkit.simulator.configs as configs
import aihwkit.simulator.configs.devices as devices

print("Available in configs:")
print([x for x in dir(configs) if not x.startswith('_')])

print("\nAvailable in devices:")
print([x for x in dir(devices) if not x.startswith('_')])
