import os
import sys
import math
import json
import argparse
from pathlib import Path

import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
torch.set_num_threads(4)
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import aihwkit
from aihwkit.nn import AnalogSequential, AnalogConv2d, AnalogLinear
from aihwkit.optim import AnalogSGD
from aihwkit.simulator.configs import InferenceRPUConfig


class AdvaitaAnalyzer:
    """
    Advaita Feasibility Engine v0.1
    Customer-grade Hardware-Aware Feasibility Analyzer for Analog In-Memory Computing (AIMC).
    """

    DEFAULT_HARDWARE_SPEC = {
        "target_hardware": "AIMC Crossbar Array",
        "adc_bits": 8,
        "dac_bits": 8,
        "tile_size": 512,
        "noise_levels": [0.00, 0.01, 0.05],
        "optimizer": {
            "lr": 0.010,
            "clip_norm": 1.0,
            "epochs": 20
        }
    }

    def __init__(self, hardware_yaml_path=None):
        if hardware_yaml_path and os.path.exists(hardware_yaml_path):
            with open(hardware_yaml_path, 'r') as f:
                self.hw_spec = yaml.safe_load(f)
        else:
            self.hw_spec = self.DEFAULT_HARDWARE_SPEC

        self.tile_size = self.hw_spec.get("tile_size", 512)
        self.opt_lr = self.hw_spec.get("optimizer", {}).get("lr", 0.010)
        self.opt_clip = self.hw_spec.get("optimizer", {}).get("clip_norm", 1.0)
        self.opt_epochs = self.hw_spec.get("optimizer", {}).get("epochs", 20)

    # -------------------------------------------------------------------------
    # 1. Model Profiler & Tiling Math
    # -------------------------------------------------------------------------
    def profile_model(self, model):
        """
        Extracts layer telemetry and crossbar tile mapping for all Conv2d and Linear layers.
        """
        layer_profiles = []
        total_params = 0
        total_tiles = 0
        total_dacs = 0
        total_adcs = 0

        layer_idx = 0
        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                layer_idx += 1
                if isinstance(module, nn.Conv2d):
                    l_type = "Conv2d"
                    in_dim = module.in_channels * module.kernel_size[0] * module.kernel_size[1]
                    out_dim = module.out_channels
                    param_count = in_dim * out_dim
                else:
                    l_type = "Linear"
                    in_dim = module.in_features
                    out_dim = module.out_features
                    param_count = in_dim * out_dim

                tiles_row = math.ceil(in_dim / self.tile_size)
                tiles_col = math.ceil(out_dim / self.tile_size)
                tiles_layer = tiles_row * tiles_col
                large_split = (in_dim > self.tile_size) or (out_dim > self.tile_size)

                layer_info = {
                    "layer_index": layer_idx,
                    "layer_name": name if name else f"layer_{layer_idx}",
                    "layer_type": l_type,
                    "in_dim": in_dim,
                    "out_dim": out_dim,
                    "param_count": param_count,
                    "tiles_row": tiles_row,
                    "tiles_col": tiles_col,
                    "total_tiles": tiles_layer,
                    "dacs_required": in_dim,
                    "adcs_required": out_dim,
                    "large_tile_split": large_split
                }

                layer_profiles.append(layer_info)
                total_params += param_count
                total_tiles += tiles_layer
                total_dacs += in_dim
                total_adcs += out_dim

        summary = {
            "total_parameterized_layers": len(layer_profiles),
            "total_weight_parameters": total_params,
            "total_crossbar_tiles": total_tiles,
            "total_dacs_required": total_dacs,
            "total_adcs_required": total_adcs,
            "tile_size": self.tile_size,
            "layers": layer_profiles
        }
        return summary

    # -------------------------------------------------------------------------
    # 2. Dynamic 5-Tier Ablation Sweep
    # -------------------------------------------------------------------------
    def run_ablation_sweep(self, model_builder_fn, dataset_fn, seeds=[42, 123, 999]):
        """
        Executes the 5-tier ablation methodology across multiple random seeds.
        """
        tiers_spec = {
            "Tier 1: FP32 Digital Control": {"type": "digital"},
            "Tier 2: 8-Bit Quantization (Noise=0.00)": {"type": "analog", "in_res": 1/255.0, "out_res": 1/255.0, "noise": 0.00},
            "Tier 3: 8-Bit Quantization (Noise=0.01)": {"type": "analog", "in_res": 1/255.0, "out_res": 1/255.0, "noise": 0.01},
            "Tier 4: 8-Bit Quantization (Noise=0.05)": {"type": "analog", "in_res": 1/255.0, "out_res": 1/255.0, "noise": 0.05},
            "Tier 5: 10-Bit ADC / 8-Bit DAC (Noise=0.05)": {"type": "analog", "in_res": 1/255.0, "out_res": 1/1023.0, "noise": 0.05}
        }

        sweep_results = {t: {"best_accs": [], "final_accs": []} for t in tiers_spec}
        criterion = nn.CrossEntropyLoss()

        run_idx = 0
        total_sweep_runs = len(tiers_spec) * len(seeds)

        for t_label, t_cfg in tiers_spec.items():
            print(f"\n--- Running Ablation Tier: {t_label} ---", flush=True)
            for seed in seeds:
                run_idx += 1
                train_loader, test_loader = dataset_fn(seed)
                torch.manual_seed(seed)

                if t_cfg["type"] == "digital":
                    model = model_builder_fn(is_analog=False)
                    opt = torch.optim.SGD(model.parameters(), lr=self.opt_lr)
                else:
                    rpu = InferenceRPUConfig()
                    rpu.forward.inp_bound = 1.0
                    rpu.forward.inp_res = t_cfg["in_res"]
                    rpu.forward.out_bound = 12.0
                    rpu.forward.out_res = t_cfg["out_res"]
                    rpu.forward.out_noise = t_cfg["noise"]
                    model = model_builder_fn(is_analog=True, rpu_config=rpu)
                    opt = AnalogSGD(model.parameters(), lr=self.opt_lr)

                best_acc = 0.0
                for ep in range(1, self.opt_epochs + 1):
                    model.train()
                    for x_b, y_b in train_loader:
                        opt.zero_grad()
                        out = model(x_b)
                        loss = criterion(out, y_b)
                        loss.backward()
                        if self.opt_clip is not None:
                            torch.nn.utils.clip_grad_norm_(model.parameters(), self.opt_clip)
                        opt.step()

                    # Eval
                    model.eval()
                    correct, total = 0, 0
                    with torch.no_grad():
                        for x_b, y_b in test_loader:
                            preds = torch.argmax(model(x_b), dim=1)
                            correct += (preds == y_b).sum().item()
                            total += y_b.size(0)
                    acc = (correct / total) * 100.0
                    if acc > best_acc:
                        best_acc = acc

                final_acc = acc
                sweep_results[t_label]["best_accs"].append(best_acc)
                sweep_results[t_label]["final_accs"].append(final_acc)
                print(f"[{run_idx:02d}/{total_sweep_runs:02d}] {t_label[:25]} (seed {seed}): Best = {best_acc:5.2f}%, Final = {final_acc:5.2f}%", flush=True)

        # Aggregate metrics
        processed_sweep = {}
        base_digital_acc = np.mean(sweep_results["Tier 1: FP32 Digital Control"]["best_accs"])

        for t_label, data in sweep_results.items():
            b_m, b_s = float(np.mean(data["best_accs"])), float(np.std(data["best_accs"]))
            f_m, f_s = float(np.mean(data["final_accs"])), float(np.std(data["final_accs"]))
            retention = float((b_m / base_digital_acc * 100.0)) if base_digital_acc > 0 else 0.0

            processed_sweep[t_label] = {
                "best_acc_mean": b_m,
                "best_acc_std": b_s,
                "final_acc_mean": f_m,
                "final_acc_std": f_s,
                "retention_pct": retention,
                "raw_best_accs": data["best_accs"],
                "raw_final_accs": data["final_accs"]
            }

        return processed_sweep

    # -------------------------------------------------------------------------
    # 3. Per-Layer Sensitivity Analysis
    # -------------------------------------------------------------------------
    def run_layer_sensitivity(self, model_builder_fn, dataset_fn, seeds=[42, 123, 999]):
        """
        Measures individual layer sensitivity by holding all layers at Tier 2 (Noise=0.0)
        and injecting Tier 4 noise (Noise=0.05) into one layer at a time.
        """
        # Determine number of analog layers
        sample_model = model_builder_fn(is_analog=True)
        analog_layer_indices = []
        for idx, layer in enumerate(sample_model):
            if isinstance(layer, (AnalogConv2d, AnalogLinear)):
                analog_layer_indices.append(idx)

        # Baseline Tier 2 Best Acc
        t2_res = self.run_ablation_sweep(model_builder_fn, dataset_fn, seeds=seeds)
        baseline_t2_best = t2_res["Tier 2: 8-Bit Quantization (Noise=0.00)"]["best_acc_mean"]

        criterion = nn.CrossEntropyLoss()
        sensitivity_results = []
        total_sens_runs = len(analog_layer_indices) * len(seeds)
        sens_run_idx = 0

        for target_idx in analog_layer_indices:
            layer_name = f"Layer_{target_idx}"
            target_layer_obj = sample_model[target_idx]
            l_type = "Conv2d" if isinstance(target_layer_obj, AnalogConv2d) else "Linear"

            seed_accs = []
            for seed in seeds:
                sens_run_idx += 1
                train_loader, test_loader = dataset_fn(seed)
                torch.manual_seed(seed)

                # Custom layer config builder
                rpu_ideal = InferenceRPUConfig()
                rpu_ideal.forward.inp_bound = 1.0; rpu_ideal.forward.inp_res = 1/255.0
                rpu_ideal.forward.out_bound = 12.0; rpu_ideal.forward.out_res = 1/255.0
                rpu_ideal.forward.out_noise = 0.00

                rpu_noisy = InferenceRPUConfig()
                rpu_noisy.forward.inp_bound = 1.0; rpu_noisy.forward.inp_res = 1/255.0
                rpu_noisy.forward.out_bound = 12.0; rpu_noisy.forward.out_res = 1/255.0
                rpu_noisy.forward.out_noise = 0.05

                model = model_builder_fn(is_analog=True, rpu_config=rpu_ideal)
                # Inject noise into target layer only
                if isinstance(model[target_idx], AnalogConv2d):
                    in_c, out_c, k_s = model[target_idx].in_channels, model[target_idx].out_channels, model[target_idx].kernel_size
                    pad = model[target_idx].padding
                    model[target_idx] = AnalogConv2d(in_c, out_c, k_s, padding=pad, bias=False, rpu_config=rpu_noisy)
                elif isinstance(model[target_idx], AnalogLinear):
                    in_f, out_f = model[target_idx].in_features, model[target_idx].out_features
                    model[target_idx] = AnalogLinear(in_f, out_f, bias=False, rpu_config=rpu_noisy)

                opt = AnalogSGD(model.parameters(), lr=self.opt_lr)
                best_acc = 0.0
                for ep in range(1, self.opt_epochs + 1):
                    model.train()
                    for x_b, y_b in train_loader:
                        opt.zero_grad()
                        out = model(x_b)
                        loss = criterion(out, y_b)
                        loss.backward()
                        if self.opt_clip is not None:
                            torch.nn.utils.clip_grad_norm_(model.parameters(), self.opt_clip)
                        opt.step()

                    model.eval()
                    correct, total = 0, 0
                    with torch.no_grad():
                        for x_b, y_b in test_loader:
                            preds = torch.argmax(model(x_b), dim=1)
                            correct += (preds == y_b).sum().item()
                            total += y_b.size(0)
                    acc = (correct / total) * 100.0
                    if acc > best_acc:
                        best_acc = acc

                seed_accs.append(best_acc)
                print(f"[Sens {sens_run_idx:02d}/{total_sens_runs:02d}] Layer {target_idx} ({l_type}, seed {seed}): Injected Best = {best_acc:5.2f}%", flush=True)

            mean_injected_acc = float(np.mean(seed_accs))
            delta_acc = float(baseline_t2_best - mean_injected_acc)

            if delta_acc < 3.0:
                sensitivity_rating = "LOW"
            elif delta_acc <= 8.0:
                sensitivity_rating = "MEDIUM"
            else:
                sensitivity_rating = "HIGH"

            sensitivity_results.append({
                "layer_index": target_idx,
                "layer_type": l_type,
                "injected_best_acc_mean": mean_injected_acc,
                "delta_accuracy": delta_acc,
                "sensitivity_rating": sensitivity_rating
            })

        return sensitivity_results

    # -------------------------------------------------------------------------
    # 4. Recommendation Engine
    # -------------------------------------------------------------------------
    def generate_recommendation(self, profile, sweep_results, sensitivity_results):
        """
        Evaluates Tier 4 & 5 retention percentages and sensitivity ratings to produce a GO/MODIFY/NO-GO verdict.
        """
        t1_best = sweep_results["Tier 1: FP32 Digital Control"]["best_acc_mean"]
        t2_best = sweep_results["Tier 2: 8-Bit Quantization (Noise=0.00)"]["best_acc_mean"]
        t4_best = sweep_results["Tier 4: 8-Bit Quantization (Noise=0.05)"]["best_acc_mean"]
        t5_best = sweep_results["Tier 5: 10-Bit ADC / 8-Bit DAC (Noise=0.05)"]["best_acc_mean"]

        t4_retention = (t4_best / t1_best * 100.0) if t1_best > 0 else 0.0
        t5_retention = (t5_best / t1_best * 100.0) if t1_best > 0 else 0.0

        quantization_penalty = t1_best - t2_best
        noise_penalty = t2_best - t4_best
        adc_recovery = t5_best - t4_best

        if t4_retention >= 85.0:
            verdict = "GO"
            verdict_summary = "Model is directly deployable on standard 8-bit AIMC crossbars with minimal accuracy drop."
        elif t5_retention >= 75.0 or any(s["sensitivity_rating"] in ["MEDIUM", "HIGH"] for s in sensitivity_results):
            verdict = "MODIFY"
            verdict_summary = "Model requires targeted hardware-aware modifications (10-Bit ADC or noise-mitigating layer tuning) to achieve acceptable deployment retention."
        else:
            verdict = "NO-GO"
            verdict_summary = "Model exhibits severe noise susceptibility (< 75% retention even under 10-Bit ADC). Full architectural refactoring is required."

        actionable_recommendations = []
        if verdict == "GO":
            actionable_recommendations.append("Deploy model directly to 8-Bit ADC/DAC crossbar tiles with standard SGD learning rate = 0.010.")
        else:
            if adc_recovery > 3.0:
                actionable_recommendations.append(f"Upgrade Output ADCs from 8-bit to 10-bit resolution to recover +{adc_recovery:.2f}% accuracy.")

            high_sens_layers = [s for s in sensitivity_results if s["sensitivity_rating"] == "HIGH"]
            if high_sens_layers:
                layer_ids = ", ".join([f"Layer {s['layer_index']} ({s['layer_type']})" for s in high_sens_layers])
                actionable_recommendations.append(f"Apply selective digital execution or 10-bit ADC routing for highly sensitive layers: {layer_ids}.")

            if quantization_penalty > 15.0:
                actionable_recommendations.append(f"Apply Quantization-Aware Training (QAT) prior to deployment to mitigate the {quantization_penalty:.2f}% 8-bit dynamic range discretization penalty.")

        return {
            "verdict": verdict,
            "verdict_summary": verdict_summary,
            "t4_retention_pct": t4_retention,
            "t5_retention_pct": t5_retention,
            "quantization_penalty_pp": quantization_penalty,
            "noise_penalty_pp": noise_penalty,
            "adc_recovery_pp": adc_recovery,
            "actionable_recommendations": actionable_recommendations
        }

    # -------------------------------------------------------------------------
    # 5. Customer Deliverable Generator (`FEASIBILITY_REPORT/`)
    # -------------------------------------------------------------------------
    def generate_report(self, profile, sweep_results, sensitivity_results, output_dir="FEASIBILITY_REPORT"):
        """
        Generates report.md, results.json, and figures/ (accuracy_vs_precision.png, layer_sensitivity.png).
        """
        out_path = Path(output_dir)
        figs_path = out_path / "figures"
        figs_path.mkdir(parents=True, exist_ok=True)

        rec = self.generate_recommendation(profile, sweep_results, sensitivity_results)

        # 5.1 JSON Output
        full_json = {
            "hardware_spec": self.hw_spec,
            "model_profile": profile,
            "ablation_sweep": sweep_results,
            "layer_sensitivity": sensitivity_results,
            "recommendations": rec
        }
        with open(out_path / "results.json", 'w') as f:
            json.dump(full_json, f, indent=2)

        # 5.2 Figure 1: 5-Tier Ablation Bar Chart
        plt.figure(figsize=(9, 5.5))
        tier_names = ["Tier 1\nFP32 Digital", "Tier 2\n8-Bit (N=0.0)", "Tier 3\n8-Bit (N=0.01)", "Tier 4\n8-Bit (N=0.05)", "Tier 5\n10-Bit ADC"]
        tier_keys = list(sweep_results.keys())
        means = [sweep_results[k]["best_acc_mean"] for k in tier_keys]
        stds = [sweep_results[k]["best_acc_std"] for k in tier_keys]

        colors = ['#2b5c8f', '#4682b4', '#5f9ea0', '#e74c3c', '#2ecc71']
        bars = plt.bar(tier_names, means, yerr=stds, capsize=5, color=colors, edgecolor='black', alpha=0.9, width=0.55)

        plt.title("Advaita Feasibility Engine: 5-Tier Ablation Sweep", fontsize=13, fontweight='bold', pad=15)
        plt.ylabel("Peak Test Accuracy (%)", fontsize=11, fontweight='bold')
        plt.ylim(0, 100)
        plt.grid(axis='y', linestyle='--', alpha=0.7)

        for bar, m in zip(bars, means):
            plt.text(bar.get_x() + bar.get_width()/2.0, m + 2.5, f"{m:.2f}%", ha='center', va='bottom', fontsize=9, fontweight='bold')

        plt.tight_layout()
        plt.savefig(figs_path / "accuracy_vs_precision.png", dpi=300)
        plt.close()

        # 5.3 Figure 2: Layer Sensitivity Chart
        plt.figure(figsize=(8, 4.5))
        l_names = [f"L{s['layer_index']} ({s['layer_type']})" for s in sensitivity_results]
        deltas = [s["delta_accuracy"] for s in sensitivity_results]

        sens_colors = []
        for d in deltas:
            if d < 3.0: sens_colors.append('#2ecc71')
            elif d <= 8.0: sens_colors.append('#f39c12')
            else: sens_colors.append('#e74c3c')

        bars2 = plt.bar(l_names, deltas, color=sens_colors, edgecolor='black', alpha=0.85, width=0.5)
        plt.axhline(3.0, color='gray', linestyle='--', label='Low/Med Threshold (3%)')
        plt.axhline(8.0, color='red', linestyle='--', label='Med/High Threshold (8%)')

        plt.title("Per-Layer Noise Sensitivity Analysis (Delta Accuracy Loss %)", fontsize=12, fontweight='bold', pad=12)
        plt.ylabel("Accuracy Loss Δ Acc (%)", fontsize=11, fontweight='bold')
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.legend(loc='upper right')

        for bar, d in zip(bars2, deltas):
            plt.text(bar.get_x() + bar.get_width()/2.0, d + 0.2, f"{d:.2f}%", ha='center', va='bottom', fontsize=9, fontweight='bold')

        plt.tight_layout()
        plt.savefig(figs_path / "layer_sensitivity.png", dpi=300)
        plt.close()

        # 5.4 Executive & Technical Markdown Report
        verdict_badge = f"**`VERDICT: {rec['verdict']}`**"
        
        md_content = f"""# Advaita Customer Hardware Feasibility Report

## Executive Verdict

{verdict_badge}

> **Executive Summary:** {rec['verdict_summary']}

---

## 1. Will My Model Run On Analog Compute?

* **Deployment Rating:** `{rec['verdict']}`
* **Target Hardware:** {self.hw_spec.get('target_hardware', 'AIMC Crossbar Array')} ({profile['tile_size']} $\\times$ {profile['tile_size']} Crossbar Tiles)
* **Total Weight Parameters:** {profile['total_weight_parameters']:,}
* **Total Crossbar Tiles Required:** {profile['total_crossbar_tiles']}
* **Total DACs Required ($N_{{\\text{{in}}}}$):** {profile['total_dacs_required']:,} (8-Bit Resolution)
* **Total ADCs Required ($N_{{\\text{{out}}}}$):** {profile['total_adcs_required']:,} (8-Bit / 10-Bit Resolution)

---

## 2. How Much Accuracy Will I Lose?

| Ablation Tier | Hardware Specifications | Peak Accuracy (Mean $\\pm$ Std) | Accuracy Retention % | Status |
|---|---|:---:|:---:|:---:|
| **Tier 1** | FP32 Digital Control Baseline | {sweep_results['Tier 1: FP32 Digital Control']['best_acc_mean']:.2f}% $\\pm$ {sweep_results['Tier 1: FP32 Digital Control']['best_acc_std']:.2f}% | 100.00% | Reference |
| **Tier 2** | 8-Bit DAC / 8-Bit ADC (Noise=0.00) | {sweep_results['Tier 2: 8-Bit Quantization (Noise=0.00)']['best_acc_mean']:.2f}% $\\pm$ {sweep_results['Tier 2: 8-Bit Quantization (Noise=0.00)']['best_acc_std']:.2f}% | {sweep_results['Tier 2: 8-Bit Quantization (Noise=0.00)']['retention_pct']:.2f}% | Ideal 8-Bit |
| **Tier 3** | 8-Bit DAC / 8-Bit ADC (Noise=0.01) | {sweep_results['Tier 3: 8-Bit Quantization (Noise=0.01)']['best_acc_mean']:.2f}% $\\pm$ {sweep_results['Tier 3: 8-Bit Quantization (Noise=0.01)']['best_acc_std']:.2f}% | {sweep_results['Tier 3: 8-Bit Quantization (Noise=0.01)']['retention_pct']:.2f}% | Low Noise |
| **Tier 4** | 8-Bit DAC / 8-Bit ADC (Noise=0.05) | {sweep_results['Tier 4: 8-Bit Quantization (Noise=0.05)']['best_acc_mean']:.2f}% $\\pm$ {sweep_results['Tier 4: 8-Bit Quantization (Noise=0.05)']['best_acc_std']:.2f}% | {sweep_results['Tier 4: 8-Bit Quantization (Noise=0.05)']['retention_pct']:.2f}% | Standard 8-Bit |
| **Tier 5** ⚡ | 8-Bit DAC / 10-Bit ADC (Noise=0.05) | {sweep_results['Tier 5: 10-Bit ADC / 8-Bit DAC (Noise=0.05)']['best_acc_mean']:.2f}% $\\pm$ {sweep_results['Tier 5: 10-Bit ADC / 8-Bit DAC (Noise=0.05)']['best_acc_std']:.2f}% | **{sweep_results['Tier 5: 10-Bit ADC / 8-Bit DAC (Noise=0.05)']['retention_pct']:.2f}%** | 10-Bit ADC Recovery |

![5-Tier Ablation Chart](figures/accuracy_vs_precision.png)

---

## 3. Which Hardware Constraint Is Responsible?

* **Converter Quantization Penalty:** **`-{rec['quantization_penalty_pp']:.2f} pp`** (Discretization to 8-bit dynamic range bounds).
* **PCM Readout Noise Penalty ($\sigma=0.05$):** **`-{rec['noise_penalty_pp']:.2f} pp`** (Active readout noise under 8-bit ADC).
* **10-Bit ADC Recovery Capacity:** **`+{rec['adc_recovery_pp']:.2f} pp`** (Restored signal resolution by upgrading output converter to 10-bit ADC).

### Per-Layer Noise Sensitivity Telemetry

| Layer Index | Layer Name | Layer Type | Injected Best Accuracy | Accuracy Loss $\\Delta$ Acc | Sensitivity Rating |
|:---:|---|:---:|:---:|:---:|:---:|
"""
        for s in sensitivity_results:
            md_content += f"| {s['layer_index']} | Layer_{s['layer_index']} | {s['layer_type']} | {s['injected_best_acc_mean']:.2f}% | {s['delta_accuracy']:.2f}% | `{s['sensitivity_rating']}` |\n"

        md_content += f"""
![Layer Sensitivity Heatmap](figures/layer_sensitivity.png)

---

## 4. What Should I Change? Actionable Engineering Recommendations

"""
        for i, rec_item in enumerate(rec['actionable_recommendations'], 1):
            md_content += f"{i}. **{rec_item}**\n"

        with open(out_path / "report.md", 'w') as f:
            f.write(md_content)

        print(f"\n[SUCCESS] Customer Feasibility Deliverables Generated in `{out_path}/`", flush=True)
        return out_path


# -------------------------------------------------------------------------
# Helper synthetic model builder for --test-synthetic
# -------------------------------------------------------------------------
def build_synthetic_cnn(is_analog=False, rpu_config=None):
    if not is_analog:
        return nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1, bias=False), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1, bias=False), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(2048, 128, bias=False), nn.ReLU(), nn.Linear(128, 10, bias=False)
        )
    else:
        if rpu_config is None:
            rpu_config = InferenceRPUConfig()
        return AnalogSequential(
            AnalogConv2d(3, 16, 3, padding=1, bias=False, rpu_config=rpu_config), nn.ReLU(), nn.MaxPool2d(2),
            AnalogConv2d(16, 32, 3, padding=1, bias=False, rpu_config=rpu_config), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), AnalogLinear(2048, 128, bias=False, rpu_config=rpu_config), nn.ReLU(), AnalogLinear(128, 10, bias=False, rpu_config=rpu_config)
        )

def get_synthetic_dataset(seed):
    torch.manual_seed(seed)
    n_train, n_test = 2000, 500
    x_train = torch.randn(n_train, 3, 32, 32)
    y_train = torch.randint(0, 10, (n_train,))
    for i in range(n_train):
        x_train[i] += 0.5 * y_train[i].item()

    x_test = torch.randn(n_test, 3, 32, 32)
    y_test = torch.randint(0, 10, (n_test,))
    for i in range(n_test):
        x_test[i] += 0.5 * y_test[i].item()

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=64, shuffle=True)
    test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=64, shuffle=False)
    return train_loader, test_loader


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Advaita Hardware Feasibility Engine v0.1")
    parser.add_argument("--test-synthetic", action="store_true", help="Run feasibility engine on Gate 1B.5 synthetic 4-layer CNN baseline")
    parser.add_argument("--hw-spec", type=str, default=None, help="Path to hardware specification YAML file")
    parser.add_argument("--output-dir", type=str, default="FEASIBILITY_REPORT", help="Output directory for deliverable reports")

    args = parser.parse_args()

    analyzer = AdvaitaAnalyzer(hardware_yaml_path=args.hw_spec)

    if args.test_synthetic or len(sys.argv) == 1:
        print("=== Executing Advaita Feasibility Engine on Gate 1B.5 Synthetic Baseline ===", flush=True)

        sample_model = build_synthetic_cnn(is_analog=False)
        profile = analyzer.profile_model(sample_model)

        print("\n--- Model Telemetry & Tiling Math ---", flush=True)
        print(f"Total Weight Parameters: {profile['total_weight_parameters']:,}")
        print(f"Total Crossbar Tiles:    {profile['total_crossbar_tiles']}")
        print(f"Total DACs / ADCs:       {profile['total_dacs_required']} DACs / {profile['total_adcs_required']} ADCs")

        print("\n--- Running 5-Tier Ablation Sweep ---", flush=True)
        sweep_res = analyzer.run_ablation_sweep(build_synthetic_cnn, get_synthetic_dataset)

        print("\n--- Running Per-Layer Sensitivity Analysis ---", flush=True)
        sens_res = analyzer.run_layer_sensitivity(build_synthetic_cnn, get_synthetic_dataset)

        report_dir = analyzer.generate_report(profile, sweep_res, sens_res, output_dir=args.output_dir)
