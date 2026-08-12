import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def generate_ablation_chart(output_path):
    tiers = [
        "Tier 1: FP32 Control",
        "Tier 2: 8-Bit (Noise=0.00)",
        "Tier 3: 8-Bit (Noise=0.01)",
        "Tier 4: 8-Bit (Noise=0.05)",
        "Tier 5: 10-Bit ADC Recovery"
    ]
    accuracies = [93.70, 92.50, 92.90, 85.82, 88.38]
    errors = [0.00, 0.00, 0.43, 0.61, 0.93]
    colors = ['#2563eb', '#3b82f6', '#60a5fa', '#ef4444', '#10b981']

    plt.figure(figsize=(9, 5), dpi=300)
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    
    bars = plt.bar(tiers, accuracies, yerr=errors, capsize=5, color=colors, edgecolor='#1e293b', linewidth=1.2, alpha=0.9)
    
    plt.axhline(y=93.70, color='#64748b', linestyle='--', linewidth=1, label='FP32 Digital Control (93.70%)')
    
    plt.ylabel('Top-1 Accuracy (%)', fontsize=12, fontweight='bold', labelpad=10)
    plt.title('Advaita 5-Tier Hardware Precision & Noise Ablation Sweep (ResNet-20 / CIFAR-10)', fontsize=13, fontweight='bold', pad=15)
    plt.ylim(75, 98)
    
    for bar, acc in zip(bars, accuracies):
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval + 1.2, f"{acc:.2f}%", ha='center', va='bottom', fontsize=10, fontweight='bold')
        
    plt.xticks(rotation=15, ha='right', fontsize=10)
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path)
    plt.close()
    print(f"[SUCCESS] Ablation chart generated cleanly at: {output_path}")

if __name__ == '__main__':
    out_img = os.path.join(os.path.dirname(__file__), "..", "FEASIBILITY_REPORT", "ablation_chart.png")
    generate_ablation_chart(os.path.abspath(out_img))
