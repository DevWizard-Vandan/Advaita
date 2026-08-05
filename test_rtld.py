import sys
import ctypes
import torch

# Dynamically load PyTorch C++ symbols with RTLD_GLOBAL so shared libs like rpu_base can resolve PyTorch symbols
try:
    ctypes.CDLL(torch._C.__file__, ctypes.RTLD_GLOBAL)
except Exception as e:
    print("ctypes CDLL note:", e)

from aihwkit.nn import AnalogLinear
print("SUCCESS: AnalogLinear imported cleanly!")
