# Project Advaita: Analog In-Memory Computing (AIMC) Core

[![DOI](https://zenodo.org/badge/1328164402.svg)](https://doi.org/10.5281/zenodo.21855200)

Welcome to **Project Advaita**, an open-source deep-tech research and intellectual property (IP) suite for **Analog In-Memory Computing (AIMC)** using IBM AIHWKit and PyTorch.

Advaita solves the **Von Neumann Memory Wall** by computing matrix-vector multiplications directly inside non-volatile resistive memory crossbar arrays (Phase-Change Memory / Resistive RAM) leveraging **Ohm's Law** ($I = V \cdot G$) and **Kirchhoff's Current Law** ($I_{total} = \sum I_i$) in $\mathcal{O}(1)$ time complexity with **zero idle electrical power refresh (0.00 Watts)**.

---

## 📁 Repository Architecture

```text
Advaita/
├── src/
│   ├── __init__.py                 # Advaita Enterprise SDK Package initialization
│   ├── advaita_compiler.py         # Automated Digital-to-Analog Compiler (`convert_to_analog`)
│   ├── analog_benchmark.py         # Digital vs Analog linear layer baseline benchmark
│   ├── hardware_aware_training.py  # Hardware-Aware Training (HWA) using AnalogSGD
│   ├── zero_power_entropy.py       # 365-Day zero-power thermodynamic drift simulation
│   ├── edge_vision_mnist.py        # Real-World Edge AI (MNIST handwriting classification)
│   ├── advaita_cnn_cifar.py        # 2D Spatial Analog CNN with 8-bit ADC/DAC Quantization
│   ├── advaita_cnn_stable.py       # Stabilized 2D Analog CNN (Grad Clip + CosineLR)
│   └── advaita_attention.py        # 8-Bit Quantized Analog Multi-Head Self-Attention
├── demo_sdk.py                     # SDK Validation: Automated digital-to-analog chip conversion
├── docs/
│   └── ADVAITA_PITCH_DLI.md        # Commercial & Technical Proposal for MeitY / DLI Scheme
├── tests/                          # Directory reserved for automated unit testing
├── notebooks/                      # Research Jupyter notebooks
├── .gitignore                      # Standard Python/VSCode ignore rules
└── README.md                       # Main repository documentation
```

---

## 🛠️ Advaita Automated SDK Compiler

Convert any conventional PyTorch model into a physical analog mixed-signal silicon IP model in one line of code:

```python
from src.advaita_compiler import convert_to_analog

# 1. Define or load standard digital PyTorch model
digital_model = MyPyTorchModel()

# 2. Automatically compile to physical Analog Crossbar IP model with 8-bit ADC/DAC limits
analog_model = convert_to_analog(digital_model, adc_bits=8, dac_bits=8, noise_level=0.05)
```

---

## 🚀 Execution Guide

Execute the modules inside your WSL / Linux Conda environment:

```bash
# 1. SDK Automated Digital-to-Analog Compiler Validation
python3 demo_sdk.py

# 2. Analog vs Digital Baseline Benchmark
python3 src/analog_benchmark.py

# 3. Hardware-Aware Training (HWA) Convergence Proof
python3 src/hardware_aware_training.py

# 4. Zero-Electricity Thermodynamic Entropy Drift Test (1 Day, 1 Month, 1 Year)
python3 src/zero_power_entropy.py

# 5. Real-World Edge AI: MNIST Handwriting Classification (94.41% Accuracy)
python3 src/edge_vision_mnist.py

# 6. 2D Spatial Analog CNN (CIFAR-10) with 8-Bit ADC/DAC Quantization Limits
python3 src/advaita_cnn_cifar.py

# 7. Mathematically Stabilized 2D Analog CNN (Grad Clip + CosineLR)
python3 src/advaita_cnn_stable.py

# 8. 8-Bit Quantized Analog Multi-Head Self-Attention Transformer Layer
python3 src/advaita_attention.py
```

---

## 📊 Benchmark Summary

| Module | Purpose | Key Result / Metric |
| :--- | :--- | :--- |
| **`demo_sdk.py`** | Automated SDK | Compiles digital PyTorch models to AIMC crossbars ($\text{MAE} = 0.0441$) |
| **`analog_benchmark.py`** | Physics Baseline | Quantifies digital vs analog output deviation ($\text{MAE} = 0.1217$) |
| **`hardware_aware_training.py`** | Noise Convergence | MSE Loss dropped from `31.32` to `0.608` (**98.06% reduction**) |
| **`zero_power_entropy.py`** | NVM Retention | Sustains 365 days non-powered storage with 0.00 W refresh |
| **`edge_vision_mnist.py`** | Real-World Vision | **94.41% Validation Accuracy** in 4 epochs under active PCM noise |
| **`advaita_cnn_cifar.py`** | 2D Spatial CNN | Converges 2D convolutions over 8-bit quantized ADC/DAC crossbars |
| **`advaita_cnn_stable.py`** | Stabilization | Eliminates noise swings; smooth accuracy climb (**58.27% Train Acc**) |
| **`advaita_attention.py`** | Transformer MHA | Resolves Multi-Head Self-Attention natively ($\text{MAE} = 0.0289$) |

---

## 📄 Proposal & Commercial Documentation

For complete business plans, EDA tooling utilization, and Multi-Project Wafer (MPW) silicon tape-out plans submitted to the **India Semiconductor Mission (ISM) / MeitY**, refer to [docs/ADVAITA_PITCH_DLI.md](file:///c:/Users/VANDAN/Projects/Advaita/docs/ADVAITA_PITCH_DLI.md).

---

## 📖 Citation

If you use Project Advaita in academic work, please cite the archived release:

```bibtex
@software{advaita_aimc_2026,
  author    = {Vandan},
  title     = {Project Advaita: Analog In-Memory Computing (AIMC) Core SDK},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.21855201},
  url       = {https://doi.org/10.5281/zenodo.21855201}
}
```

**DOI (latest):** `10.5281/zenodo.21855201`  
**DOI (pinned release):** `10.5281/zenodo.21855200`
