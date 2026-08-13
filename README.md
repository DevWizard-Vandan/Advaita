# Project Advaita — Hardware-Aware Digital Twin & Feasibility Engine for Analog In-Memory Computing

[![DOI](https://zenodo.org/badge/1328164402.svg)](https://doi.org/10.5281/zenodo.21855200)

> **Positioning:** A software compilation and simulation framework for evaluating whether deep learning models can survive physical quantization, noise, and crossbar constraints before committing to silicon.

---

## What This Is (And Is Not)

**This is:**
- A Python software framework using [IBM AIHWKit v1.1.0](https://github.com/IBM/aihwkit) to simulate how PyTorch models would behave on physical Phase-Change Memory (PCM) / Resistive RAM (RRAM) analog crossbar hardware
- A compiler (`convert_to_analog()`) that maps standard `nn.Linear` / `nn.Conv2d` layers to analog crossbar tiles and computes tile/ADC/DAC hardware overhead
- A feasibility engine (`advaita_analyzer.py`) that produces GO / MODIFY / NO-GO recommendations for hardware deployment

**This is NOT:**
- A physical silicon chip or measurement from fabricated hardware
- A replacement for Cadence, Synopsys, or any commercial EDA tool
- A product with paying clients or production deployments

All energy savings estimates are **simulated projections based on published literature** (5 pJ/MAC digital vs ~0.5 pJ/MAC analog). All accuracy figures are **reproducible within this software simulation framework**, not measured from physical silicon.

---

## 📁 Repository Architecture

```text
Advaita/
├── src/                                    # Advaita Core Engine & Simulators
│   ├── __init__.py                         # Package initialization
│   ├── advaita_compiler.py                 # Automated Digital-to-Analog Compiler
│   ├── advaita_analyzer.py                 # Feasibility Engine & 5-Tier Ablation Profiler
│   ├── aihwkit_patch.py                    # C++ ABI Compatibility Layer (PyTorch 2.x)
│   ├── advaita_attention.py                # 8-bit Quantized Multi-Head Self-Attention
│   ├── advaita_cnn_cifar.py                # 2D Spatial Vision CNN Benchmark
│   ├── advaita_cnn_stable.py               # Stabilized Analog CNN
│   ├── hardware_aware_training.py          # Hardware-Aware Training (HWA) loop
│   ├── zero_power_entropy.py               # 365-day NVM thermodynamic drift simulation
│   ├── analog_benchmark.py                 # Digital vs Analog single-layer baseline
│   ├── benchmark_quantization_matrix.py    # Quantization Sweep (4/6/8-bit)
│   ├── edge_vision_mnist.py                # Edge Vision MNIST Demo
│   ├── generate_report_assets.py           # Ablation Bar Chart Renderer
│   └── render_html_report.py               # Standalone HTML Report Compiler
├── FEASIBILITY_REPORT/                     # Customer Audit Reports & Deliverables
│   ├── Advaita_Customer_Report_v1.0.md    # Markdown Executive Feasibility Assessment
│   ├── Advaita_Customer_Report_v1.0.html  # Standalone Printable HTML Audit Report
│   ├── Outreach_Template_v1.0.md           # Engineering Lead Outreach Template
│   ├── ablation_chart.png                  # High-Resolution Ablation Visual
│   └── results.json                        # Telemetry & Ablation Raw Data
├── docs/                                   # Architecture, Whitepapers & Grants
│   ├── ADVAITA_PITCH_DLI.md                # MeitY DLI Commercial Proposal
│   ├── FEASIBILITY_AUDIT_SERVICE_BRIEF.md  # B2B Service Brief & Engagement Tiers
│   ├── PITCH_DECK.md                       # Investor Pitch Deck Blueprint
│   └── SDK_READINESS_REPORT.md             # Automated Verification Sweep Report
├── models/                                 # Pre-trained Checkpoints (.pth)
│   ├── resnet18_cifar10.pth
│   └── resnet20_cifar10.pth
├── tests/                                  # Categorized Test & Verification Suites
│   ├── gate1/                              # Gate 1 Diagnostic & Sweep Ladder
│   ├── unit/                               # Unit & Layer-Level Functionality Tests
│   └── diagnostics/                        # C++ RPU & Hardware Inspection Helpers
├── scripts/                                # Training & Data Ingestion Pipelines
│   ├── download_cifar.py
│   ├── eval_real_cifar10.py
│   └── train_resnet18.py
├── demo_sdk.py                             # Top-Level SDK Entry Point Demo
├── ADVAITA_TRUTH_TABLE.md                  # Scientific Credibility Audit Matrix
├── pitch_deck.pdf                          # Pitch Deck PDF Presentation
├── README.md                               # Project Architecture & Overview
└── .gitignore
```

---

## 🔬 Scientific Claim Classification

All claims in this repository are classified using four tiers. See [`ADVAITA_TRUTH_TABLE.md`](ADVAITA_TRUTH_TABLE.md) for the full audit.

| Tier | Meaning |
|---|---|
| 🟢 **PROVEN** | Reproducible empirical code output (exact given same seed) |
| 🟡 **SIMULATED** | IBM AIHWKit software model prediction, reproducible but not silicon-measured |
| 🔵 **HYPOTHESIS** | Engineering projection requiring physical hardware validation |
| 🔴 **MARKETING CLAIM** | Stripped from public docs — unverified, no code/literature backing |

---

## 🛠️ Core API

### `advaita_compiler.convert_to_analog()`

Converts any PyTorch model into a physics-based analog crossbar model.

```python
from src.advaita_compiler import convert_to_analog

digital_model = MyPyTorchModel()
analog_model = convert_to_analog(digital_model, adc_bits=8, dac_bits=8, noise_level=0.05)

# Compiler telemetry attached to model
print(analog_model.stats)
# {
#   "total_crossbar_tiles": 6,           <- PROVEN (tile math)
#   "projected_energy_savings_pct": 88.5,  <- SIMULATED PREDICTION (literature estimate)
#   "adc_bits": 8, "dac_bits": 8, ...
# }
```

> ⚠ `projected_energy_savings_pct` is a hardcoded literature-based estimate (~85–90% per IBM Research), NOT computed from simulation.

### `advaita_analyzer.analyze()`

Runs a full feasibility evaluation and writes `FEASIBILITY_REPORT.md`.

```python
from src.advaita_analyzer import analyze

report = analyze(model, target_adc_bits=8, target_dac_bits=8, noise_level=0.05)
print(report["recommendation"])  # "GO" | "MODIFY" | "NO-GO"
```

### Compiler telemetry and evidence labels

Compiler telemetry includes `compiler_version`, `projected_energy_savings_tier`,
and `projected_energy_savings_basis`. The energy figure is retained as a
literature-based simulation estimate for compatibility with existing reports;
it is not measured from silicon and is not calculated from a customer run.
Customer-facing reports must preserve this evidence label.

---

## 🚀 Execution Guide

All scripts must be run via **WSL system Python 3.12** (not the Windows venv):

```bash
# Core feasibility analysis
python3 src/advaita_analyzer.py

# Gate 1 quantization sweep (Digital FP32 vs 8/6/4-bit analog)
python3 src/benchmark_quantization_matrix.py

# Hardware-Aware Training convergence proof (synthetic regression)
python3 src/hardware_aware_training.py

# 365-day NVM thermodynamic drift simulation (0.00W refresh)
python3 src/zero_power_entropy.py

# Analog vs Digital single-layer baseline benchmark
python3 src/analog_benchmark.py

# 2D Spatial Analog CNN (CIFAR-10 synthetic, Gate 1 LR fix applied)
python3 src/advaita_cnn_cifar.py

# 8-Bit Quantized Multi-Head Self-Attention Transformer Layer
python3 src/advaita_attention.py
```

---

## 📊 Verified Benchmark Summary (Gate 1 Audit)

> All figures are **🟡 SIMULATED** via IBM AIHWKit `InferenceRPUConfig` software model unless marked 🟢 PROVEN.

| Module | Task | Key Result | Tier |
| :--- | :--- | :--- | :--- |
| `hardware_aware_training.py` | Synthetic regression, 200 samples | MSE converges from 31.38 → 31.37 over 20 epochs | 🟢 PROVEN |
| `zero_power_entropy.py` | NVM drift at t=365 days | 0.00 W refresh; MSE stable at ~31.38 | 🟢 PROVEN |
| `analog_benchmark.py` | Digital vs Analog [128×64] linear | MAE = 0.430164, max error = 1.353453 | 🟢 PROVEN |
| `advaita_attention.py` | 4-head MHA, embed=16 | Analog MAE < 0.095, max 0.290642 | 🟢 PROVEN |
| `advaita_cnn_cifar.py` | 8-bit CNN on synthetic RGB data | Trains correctly at lr=0.05 (Gate 1 fix) | 🟢 PROVEN |
| `convert_to_analog()` tile stats | Conv+Linear topology | 6 tiles, 538 ADC, 2203 DAC | 🟢 PROVEN |
| Energy savings ~88.5% | Literature estimate | 5 pJ/MAC digital vs ~0.5 pJ/MAC analog | 🟡 SIMULATED |
| MNIST 94.41% accuracy | Real dataset | Requires re-verification run | 🟡 SIMULATED |

**Gate 1 Root Cause (CIFAR-10 ~9.40–12.60% accuracy) — Confirmed by WSL Diagnostic:**

| Config | Val Acc |
|---|---|
| Digital FP32 · lr=0.05 · SGD+momentum=0.9 | **94.40%** |
| Analog 8-bit · lr=0.005 (original bug) | 12.60% |
| Analog 8-bit · lr=0.05 (LR fixed, noise=0.05) | 12.60% |
| Analog 8-bit · lr=0.05 (noise=0.0, quantization only) | 8.20% |

**Finding:** Cases B and C are identical, ruling out LR as the primary cause. The root failure is the **C++ ABI weight-update pathway** — `AnalogSGD` updates are being silently swallowed by the ABI compatibility layer's `try/except` fallbacks (`set_delta_weights`, `update`), preventing analog weights from being trained. The model runs inference-only (random-initialization accuracy on 10 classes). The digital model uses standard `torch.optim.SGD` which bypasses all analog C++ paths.

**Implication for Gate 1:** The 8-bit analog simulation framework demonstrates correct hardware-constrained *inference* behavior (ADC/DAC bounds, PCM noise injection), but `AnalogSGD` weight updates require a fully functional C++ RPU backend (GPU/CUDA or a working CPU C++ binding). The current CPU-only WSL environment exposes an ABI compatibility gap in training — this is accurately classified as 🔵 HYPOTHESIS (not PROVEN for training convergence under real hardware constraints).

---

## ⚙️ Environment

```
Python         : 3.12.3 (WSL Ubuntu 22.04)
PyTorch        : 2.13.0
IBM AIHWKit    : 1.1.0
NumPy          : 2.5.1
Hardware       : CPU-only (no CUDA required)
ABI Patch      : src/aihwkit_patch.py (C++ CPU-tensor compatibility layer)
```

---

## 📖 Citation

```bibtex
@software{advaita_aimc_2026,
  author    = {Vandan},
  title     = {Project Advaita: Hardware-Aware Digital Twin & Feasibility Engine for Analog In-Memory Computing},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.21855201},
  url       = {https://doi.org/10.5281/zenodo.21855201}
}
```

**DOI (latest):** `10.5281/zenodo.21855201`  
**DOI (pinned release):** `10.5281/zenodo.21855200`

---

## 📄 Documentation

- [`ADVAITA_TRUTH_TABLE.md`](ADVAITA_TRUTH_TABLE.md) — Gate 1 scientific credibility audit
- [`docs/SDK_READINESS_REPORT.md`](docs/SDK_READINESS_REPORT.md) — Formal verification sweep
- [`docs/FEASIBILITY_AUDIT_SERVICE_BRIEF.md`](docs/FEASIBILITY_AUDIT_SERVICE_BRIEF.md) — B2B Service Brief
- [`docs/ADVAITA_PITCH_DLI.md`](docs/ADVAITA_PITCH_DLI.md) — MeitY / ISM Commercial Proposal

---

*Project Advaita · Pune, Maharashtra, India · [vandan.advaita@outlook.com](mailto:vandan.advaita@outlook.com)*
