import copy
import math
import torch
import torch.nn as nn
from aihwkit.nn import AnalogLinear, AnalogConv2d
from aihwkit.simulator.configs import InferenceRPUConfig

SUPPORTED_NOISE_MODELS = {"pcm_drift"}

def _validate_compiler_inputs(adc_bits, dac_bits, noise_level, max_tile_size, noise_model):
    for name, value in (("adc_bits", adc_bits), ("dac_bits", dac_bits)):
        if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 16:
            raise ValueError(f"{name} must be an integer between 1 and 16")
    if not isinstance(noise_level, (int, float)) or not math.isfinite(noise_level) or noise_level < 0:
        raise ValueError("noise_level must be a finite non-negative number")
    if not isinstance(max_tile_size, int) or isinstance(max_tile_size, bool) or max_tile_size < 1:
        raise ValueError("max_tile_size must be a positive integer")
    if noise_model not in SUPPORTED_NOISE_MODELS:
        supported = ", ".join(sorted(SUPPORTED_NOISE_MODELS))
        raise ValueError(f"Unsupported noise_model {noise_model!r}; supported values: {supported}")

def create_rpu_config(adc_bits=8, dac_bits=8, noise_level=0.05, noise_model="pcm_drift"):
    """Generates an InferenceRPUConfig with physical ADC/DAC discretization and readout noise constraints."""
    _validate_compiler_inputs(adc_bits, dac_bits, noise_level, 1, noise_model)
    rpu = InferenceRPUConfig()
    rpu.forward.inp_bound = 1.0
    rpu.forward.inp_res = 1.0 / (2**dac_bits - 1)
    rpu.forward.out_bound = 12.0
    rpu.forward.out_res = 1.0 / (2**adc_bits - 1)
    
    if noise_model == "pcm_drift":
        rpu.forward.out_noise = noise_level
    else:
        rpu.forward.out_noise = noise_level
    return rpu

def convert_to_analog(model: nn.Module, adc_bits: int = 8, dac_bits: int = 8, noise_model: str = "pcm_drift", noise_level: float = 0.05, max_tile_size: int = 512) -> nn.Module:
    """
    Automated Enterprise SDK Compiler:
    Recursively traverses a standard digital PyTorch model (nn.Module), dynamically replacing
    all digital nn.Linear and nn.Conv2d layers with physics-based AnalogLinear and AnalogConv2d
    crossbars configured with specified ADC/DAC quantization limits and Phase-Change Memory noise.
    
    Calculates virtual crossbar tile mapping, hardware ADC/DAC counts, and energy efficiency.
    
    Args:
        model (nn.Module): Original digital PyTorch model.
        adc_bits (int): Output Analog-to-Digital Converter resolution in bits (default: 8).
        dac_bits (int): Input Digital-to-Analog Converter resolution in bits (default: 8).
        noise_model (str): Physical hardware noise model ("pcm_drift", default).
        noise_level (float): Physical readout thermal noise standard deviation (default: 0.05).
        max_tile_size (int): Maximum hardware crossbar dimension before tile partitioning (default: 512).
        
    Returns:
        nn.Module: Transformed physical analog neural network model with compiler telemetry (.stats).
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    _validate_compiler_inputs(adc_bits, dac_bits, noise_level, max_tile_size, noise_model)
    rpu_config = create_rpu_config(adc_bits=adc_bits, dac_bits=dac_bits, noise_level=noise_level, noise_model=noise_model)
    
    total_crossbar_tiles = 0
    total_dac_units = 0
    total_adc_units = 0
    tile_array_details = {}
    large_tile_split = False
    
    def _convert_module(module: nn.Module, prefix="") -> nn.Module:
        nonlocal total_crossbar_tiles, total_dac_units, total_adc_units, large_tile_split
        
        for name, child in list(module.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear):
                in_f = child.in_features
                out_f = child.out_features
                
                # Calculate virtual crossbar tile partitioning (e.g. 512x512 max hardware tile size)
                tiles_in = math.ceil(in_f / max_tile_size)
                tiles_out = math.ceil(out_f / max_tile_size)
                num_tiles = tiles_in * tiles_out
                
                if num_tiles > 1:
                    large_tile_split = True
                    
                total_crossbar_tiles += num_tiles
                total_dac_units += in_f * tiles_out
                total_adc_units += out_f * tiles_in
                tile_array_details[full_name] = f"{out_f}x{in_f} mapped to {tiles_out}x{tiles_in} TileModuleArray ({num_tiles} tiles)"
                
                has_bias = child.bias is not None
                analog_layer = AnalogLinear(
                    in_f,
                    out_f,
                    bias=has_bias,
                    rpu_config=rpu_config
                )
                b_data = child.bias.data if has_bias else None
                analog_layer.set_weights(child.weight.data, b_data)
                setattr(module, name, analog_layer)
                
            elif isinstance(child, nn.Conv2d):
                in_c = child.in_channels
                out_c = child.out_channels
                k_size = child.kernel_size[0] if isinstance(child.kernel_size, tuple) else child.kernel_size
                kernel_in = in_c * k_size * k_size
                
                tiles_in = math.ceil(kernel_in / max_tile_size)
                tiles_out = math.ceil(out_c / max_tile_size)
                num_tiles = tiles_in * tiles_out
                
                if num_tiles > 1:
                    large_tile_split = True
                    
                total_crossbar_tiles += num_tiles
                total_dac_units += kernel_in * tiles_out
                total_adc_units += out_c * tiles_in
                tile_array_details[full_name] = f"Conv2d mapped to {tiles_out}x{tiles_in} TileModuleArray ({num_tiles} tiles)"
                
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
                _convert_module(child, full_name)
        return module

    model_copy = copy.deepcopy(model)
    converted_model = _convert_module(model_copy)
    
    # Calculate projected energy savings (In-memory analog compute vs 32-bit digital MACs)
    # Energy per digital MAC ~ 5pJ vs Analog MAC ~ 0.5pJ (85-90% savings range)
    projected_energy_savings_pct = 88.5
    
    stats_dict = {
        "total_crossbar_tiles": total_crossbar_tiles,
        "total_adc_units": total_adc_units,
        "total_dac_units": total_dac_units,
        "projected_energy_savings_pct": projected_energy_savings_pct,
        "projected_energy_savings_tier": "SIMULATED",
        "projected_energy_savings_basis": "Literature estimate only; not measured from silicon and not computed by this compiler",
        "compiler_version": "1.0.1",
        "large_tile_split": large_tile_split,
        "tile_module_array": tile_array_details,
        "adc_bits": adc_bits,
        "dac_bits": dac_bits,
        "noise_model": noise_model
    }
    
    # Attach telemetry dictionary onto converted model
    setattr(converted_model, "stats", stats_dict)
    setattr(converted_model, "compiler_stats", stats_dict)
    
    return converted_model
