import inspect
from aihwkit.nn.modules.linear import AnalogLinear

print("=== AnalogLinear __init__ source ===")
print(inspect.getsource(AnalogLinear.__init__))

print("=== AnalogLinear reset_parameters source ===")
print(inspect.getsource(AnalogLinear.reset_parameters))
