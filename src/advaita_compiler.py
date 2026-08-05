import copy
import torch
import torch.nn as nn
from aihwkit.nn import AnalogLinear, AnalogConv2d
from aihwkit.simulator.configs import InferenceRPUConfig

def create_rpu_config(adc_bits=8, dac_bits=8, noise_level=0.05):
    """Generates an InferenceRPUConfig with physical ADC/DAC discretization and readout noise constraints."""
    rpu = InferenceRPUConfig()
    rpu.forward.inp_bound = 1.0
    rpu.forward.inp_res = 1.0 / (2**dac_bits - 1)
    rpu.forward.out_bound = 12.0
    rpu.forward.out_res = 1.0 / (2**adc_bits - 1)
    rpu.forward.out_noise = noise_level
    return rpu

def convert_to_analog(model: nn.Module, adc_bits: int = 8, dac_bits: int = 8, noise_level: float = 0.05) -> nn.Module:
    """
    Automated Enterprise SDK Compiler:
    Recursively traverses a standard digital PyTorch model (nn.Module), dynamically replacing
    all digital nn.Linear and nn.Conv2d layers with physics-based AnalogLinear and AnalogConv2d
    crossbars configured with specified ADC/DAC quantization limits and Phase-Change Memory noise.
    
    Args:
        model (nn.Module): Original digital PyTorch model.
        adc_bits (int): Output Analog-to-Digital Converter resolution in bits (default: 8).
        dac_bits (int): Input Digital-to-Analog Converter resolution in bits (default: 8).
        noise_level (float): Physical readout thermal noise standard deviation (default: 0.05).
        
    Returns:
        nn.Module: Transformed physical analog neural network model.
    """
    rpu_config = create_rpu_config(adc_bits=adc_bits, dac_bits=dac_bits, noise_level=noise_level)
    
    def _convert_module(module: nn.Module) -> nn.Module:
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear):
                has_bias = child.bias is not None
                analog_layer = AnalogLinear(
                    child.in_features,
                    child.out_features,
                    bias=has_bias,
                    rpu_config=rpu_config
                )
                b_data = child.bias.data if has_bias else None
                analog_layer.set_weights(child.weight.data, b_data)
                setattr(module, name, analog_layer)
            elif isinstance(child, nn.Conv2d):
                has_bias = child.bias is not None
                analog_layer = AnalogConv2d(
                    child.in_channels,
                    child.out_channels,
                    kernel_size=child.kernel_size,
                    stride=child.stride,
                    padding=child.padding,
                    dilation=child.dilation,
                    groups=child.groups,
                    bias=has_bias,
                    rpu_config=rpu_config
                )
                b_data = child.bias.data if has_bias else None
                analog_layer.set_weights(child.weight.data, b_data)
                setattr(module, name, analog_layer)
            else:
                _convert_module(child)
        return module

    model_copy = copy.deepcopy(model)
    return _convert_module(model_copy)
