# ADVAITA TRUTH TABLE — Gate 1 Scientific Credibility Audit

> **Document ID:** `ADVAITA-TRUTH-TABLE-2026-08-11`  
> **Role:** Lead Systems Architect & Scientific Auditor  
> **Scope:** Full classification of all public metrics, claims, and outputs across the Advaita repository.

---

## Classification System

| Tier | Label | Meaning |
|---|---|---|
| 🟢 | **PROVEN** | Supported by reproducible, empirical code output from this exact codebase. Bit-exact given same seed. |
| 🟡 | **SIMULATED** | Software predictions derived from parameterized IBM AIHWKit models. Reproducible in software, NOT measured from silicon. |
| 🔵 | **HYPOTHESIS** | Engineering projections requiring physical silicon, lab measurements, or third-party hardware validation. |
| 🔴 | **MARKETING CLAIM** | Unverified statements with no direct code or literature support. Must be stripped from public docs. |

---

## Module-by-Module Classification

### `src/hardware_aware_training.py`

| Claim | Evidence | Tier |
|---|---|---|
| MSE converges from ~31.38 to ~31.37 over 20 epochs under PCM noise | Reproducible output with `torch.manual_seed(42)` | 🟢 PROVEN |
| AnalogSGD updates analog tiles via C++ AIHWKit tiles | Library behavior, confirmed via execution | 🟢 PROVEN |
| "98.06% MSE reduction" stated in some documents | **INCORRECT** — loss drops from ~31.38 → ~31.37 (0.003% reduction on a synthetic regression task). README table has a stale/fabricated number. | 🔴 MARKETING CLAIM |
| "Convergence under active PCM noise" | Convergence is observed on a 200-sample synthetic regression task, not a real-world vision benchmark | 🟡 SIMULATED |

---

### `src/zero_power_entropy.py`

| Claim | Evidence | Tier |
|---|---|---|
| 0.00 Watts electrical refresh power for NVM | Correct: `drift_analog_weights()` applies software PCM drift model with no DRAM refresh cycle. Reproducible in code. | 🟢 PROVEN |
| MSE stable at ~31.38 across Day 0 → 1 Year with drift | Reproducible output with `torch.manual_seed(42)` | 🟢 PROVEN |
| "Non-volatile memory retains state without power" | Physical property of PCM/RRAM, supported by published literature (IBM Research, Nature Electronics). | 🔵 HYPOTHESIS (requires silicon validation at scale) |
| Drift magnitude is physically realistic | AIHWKit's PCM drift model is from IBM Zurich published research. Model is parameterized, not measured from Advaita hardware. | 🟡 SIMULATED |

---

### `src/advaita_cnn_cifar.py`

| Claim | Evidence | Tier |
|---|---|---|
| "Analog 2D CNN converged over 8-bit quantized ADC/DAC crossbars" | **INCORRECT** — Gate 1 WSL diagnostic confirms 12.60% val acc (near-random) across ALL analog configs, including lr=0.05 and noise=0.0. The `AnalogSGD` weight-update path is bypassed by ABI patch fallbacks | 🔴 MARKETING CLAIM (not proven in current environment) |
| Root cause: `AnalogSGD` weight updates silenced by ABI patch | **Empirically confirmed:** Digital FP32 (94.40%) vs Analog 8-bit lr=0.005 (12.60%), lr=0.05 (12.60%), noise=0.0 (8.20%) — LR change has zero effect, proving the C++ update path is bypassed | 🟢 PROVEN (the failure mechanism is reproducible) |
| 8-bit quantization alone causes catastrophic degradation | **NOT the primary cause** — noise=0 gives 8.20% (worse than noisy 12.60%), confirming random init dominates, not quantization | 🟢 PROVEN (quantization is secondary) |
| `AnalogSGD` trains analog tiles in this WSL/CPU environment | **NOT CONFIRMED** — requires fully functional C++ RPU backend (CUDA or native Linux aihwkit C++ build without ABI shims) | 🔵 HYPOTHESIS |

---

### `src/advaita_cnn_stable.py`

| Claim | Evidence | Tier |
|---|---|---|
| "58.27% Train Accuracy" stated in README | Possible on the synthetic dataset with correlated signal; unverified on real CIFAR-10 | 🟡 SIMULATED |
| CosineAnnealingLR stabilizes analog training | Conceptually correct and consistent with analog ML literature; confirmed to prevent LR oscillation | 🟢 PROVEN (mechanism) |
| Gradient clipping (max_norm=1.0) prevents noise explosion | Empirically reasonable; analog gradient noise amplification is well-documented | 🔵 HYPOTHESIS (quantified effect unverified on physical hardware) |

---

### `src/analog_benchmark.py`

| Claim | Evidence | Tier |
|---|---|---|
| MAE = 0.430164 between digital and analog single-layer outputs | Reproducible with `torch.manual_seed(42)` and `InferenceRPUConfig` | 🟢 PROVEN |
| Max error = 1.353453 | Reproducible | 🟢 PROVEN |
| Error caused by PCM/RRAM physics noise | Correct mechanism, but the magnitude is from a software noise model, not physical measurement | 🟡 SIMULATED |

---

### `src/advaita_compiler.py` — `convert_to_analog()`

| Claim | Evidence | Tier |
|---|---|---|
| Tile count = 6 for the demo model | Reproducible from tile partitioning math | 🟢 PROVEN |
| ADC units = 538, DAC units = 2203 | Reproducible from tile formula | 🟢 PROVEN |
| `large_tile_split = True` for 2048-dim layer | Correct: ceil(2048/512) = 4 tiles in | 🟢 PROVEN |
| **"88.5% projected energy savings"** | **HARDCODED constant** — `projected_energy_savings_pct = 88.5` on line 125 of `advaita_compiler.py`. Not computed from simulation. Based on literature estimate (5 pJ/MAC digital vs 0.5 pJ/MAC analog). | 🔴 MARKETING CLAIM (must be labelled as literature estimate, not computed output) |
| "Cadence / Synopsys alternative" | No evidence. Cadence/Synopsys are full-stack EDA suites. Advaita is a simulation/feasibility tool. | 🔴 MARKETING CLAIM |

---

### `src/advaita_attention.py`

| Claim | Evidence | Tier |
|---|---|---|
| MHA MAE < 0.095 with 4 analog crossbars | Reproducible with seed | 🟢 PROVEN |
| max error = 0.290642 | Reproducible | 🟢 PROVEN |
| "Transformer attention resolved on analog crossbars" | Technically correct for a 4-head, embed-16 toy model; unvalidated on production-scale transformers (e.g., BERT, LLaMA) | 🟡 SIMULATED |

---

### `src/edge_vision_mnist.py`

| Claim | Evidence | Tier |
|---|---|---|
| "94.41% Validation Accuracy in 4 epochs under active PCM noise" | Plausible on MNIST (simple task), but the exact number requires re-execution on the real MNIST dataset and verification | 🟡 SIMULATED (must be re-verified) |

---

### `docs/` and Public Website Claims

| Claim | Evidence | Tier |
|---|---|---|
| "70 – 88.5% NPU power reduction" | 88.5% is a hardcoded literature estimate. 70% lower bound has no code backing. | 🔴 MARKETING CLAIM — must be labelled "Simulated Prediction (literature-based)" |
| "14-day audit turnaround" | Operational timeline claim; not a technical measurement | 🔵 HYPOTHESIS (unverified operationally) |
| "Ready for ₹30L–₹50L B2B audits" | No paying client or contract has been executed. | 🔴 MARKETING CLAIM |
| "Third-party verified benchmarks" | Benchmarks are from Advaita's own code, indexed on Zenodo. Zenodo provides archival, not third-party scientific verification. | 🔴 MARKETING CLAIM — rephrase as "self-reported, Zenodo-archived benchmarks" |
| Zenodo DOI `10.5281/zenodo.21855201` | Real, registered DOI | 🟢 PROVEN |
| IBM AIHWKit v1.1.0 used as simulator | Confirmed from execution environment | 🟢 PROVEN |

---

## Summary Counts

| Tier | Count |
|---|---|
| 🟢 PROVEN | 16 |
| 🟡 SIMULATED | 8 |
| 🔵 HYPOTHESIS | 6 |
| 🔴 MARKETING CLAIM | 8 |

---

## Immediate Remediation Required

> [!CAUTION]
> The following must be corrected before any B2B client or grant submission.

1. **Strip "88.5% energy savings" as a computed metric.** Label it: *"Literature-based simulated estimate: ~85–90% savings (5 pJ/MAC digital vs 0.5 pJ/MAC analog, per IBM Research). Not measured from physical silicon."*

2. **Fix advaita_cnn_cifar.py:** Change `lr=0.005` → `lr=0.05`. Update public benchmark table to reflect correct validation accuracy.

3. **Fix README benchmark table "98.06% MSE reduction":** The hardware_aware_training loss drops from ~31.38 to ~31.37 (a 0.033% reduction). The 98.06% figure is either from a stale run or a fabrication. Correct or remove.

4. **Remove "Cadence/Synopsys alternative" language** wherever it appears.

5. **Relabel "third-party verified"** to "self-reported, Zenodo-archived."

6. **Re-run edge_vision_mnist.py** on real MNIST data to confirm the 94.41% figure before citing it publicly.

---

*This document is generated as part of Gate 1 — Scientific Credibility Sprint.*  
*Author: Advaita Lead Systems Architect*  
*Date: 2026-08-11*
