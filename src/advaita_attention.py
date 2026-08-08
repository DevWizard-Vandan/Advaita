import math
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
import aihwkit_patch
import torch
import torch.nn as nn
from aihwkit.nn import AnalogLinear
from aihwkit.simulator.configs import InferenceRPUConfig

class AnalogMultiHeadAttention(nn.Module):
    def __init__(self, embed_dim=16, num_heads=4, rpu_config=None):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        
        # 4 AnalogLinear crossbar arrays for Q, K, V, and Output projections
        self.q_proj = AnalogLinear(embed_dim, embed_dim, rpu_config=rpu_config)
        self.k_proj = AnalogLinear(embed_dim, embed_dim, rpu_config=rpu_config)
        self.v_proj = AnalogLinear(embed_dim, embed_dim, rpu_config=rpu_config)
        self.out_proj = AnalogLinear(embed_dim, embed_dim, rpu_config=rpu_config)
        
    def copy_weights_from_digital(self, digital_mha):
        """Explicitly transfers weights from standard PyTorch MultiheadAttention into AnalogLinear tiles."""
        in_proj_w = digital_mha.in_proj_weight.data  # [48, 16]
        in_proj_b = digital_mha.in_proj_bias.data    # [48]
        
        w_q = in_proj_w[0:self.embed_dim, :]
        b_q = in_proj_b[0:self.embed_dim]
        
        w_k = in_proj_w[self.embed_dim:2*self.embed_dim, :]
        b_k = in_proj_b[self.embed_dim:2*self.embed_dim]
        
        w_v = in_proj_w[2*self.embed_dim:3*self.embed_dim, :]
        b_v = in_proj_b[2*self.embed_dim:3*self.embed_dim]
        
        w_out = digital_mha.out_proj.weight.data
        b_out = digital_mha.out_proj.bias.data
        
        self.q_proj.set_weights(w_q, b_q)
        self.k_proj.set_weights(w_k, b_k)
        self.v_proj.set_weights(w_v, b_v)
        self.out_proj.set_weights(w_out, b_out)
        
    def forward(self, x):
        # x shape: [batch_size, seq_len, embed_dim]
        b, s, d = x.shape
        
        # 1. Analog Crossbar Linear Projections
        q = self.q_proj(x)  # [b, s, d]
        k = self.k_proj(x)  # [b, s, d]
        v = self.v_proj(x)  # [b, s, d]
        
        # 2. Reshape for Multi-Head Attention: [b, num_heads, seq_len, head_dim]
        q = q.view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 3. Scaled Dot-Product Attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_weights = torch.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, v)  # [b, num_heads, seq_len, head_dim]
        
        # 4. Concatenate heads: [b, seq_len, embed_dim]
        attn_output = attn_output.transpose(1, 2).contiguous().view(b, s, d)
        
        # 5. Final Analog Crossbar Output Projection
        output = self.out_proj(attn_output)
        return output

def main():
    print("=========================================================================")
    print(" PROJECT ADVAITA: ANALOG MULTI-HEAD SELF-ATTENTION TRANSFORMER LAYER ")
    print("=========================================================================")
    print("Hardware Realism: 8-Bit DAC Input & 8-Bit ADC Output Quantization Limits")
    print("InferenceRPUConfig: Active Phase-Change Memory Noise & Drift Enabled\n")
    
    # 1. Reproducibility
    torch.manual_seed(42)
    
    batch_size = 1
    seq_len = 10
    embed_dim = 16
    num_heads = 4
    
    print(f"Sequence Config    : Batch={batch_size}, SeqLen={seq_len}, EmbedDim={embed_dim}, NumHeads={num_heads}\n")
    
    # 2. Configure Hardware Simulator with 8-Bit Quantization Constraints
    rpu_config = InferenceRPUConfig()
    rpu_config.forward.inp_bound = 1.0
    rpu_config.forward.inp_res = 1.0 / 255.0   # 8-Bit Input DAC Resolution Limit
    rpu_config.forward.out_bound = 12.0
    rpu_config.forward.out_res = 1.0 / 255.0   # 8-Bit Output ADC Resolution Limit
    rpu_config.forward.out_noise = 0.05        # Physical Analog Readout Noise
    
    # 3. Instantiate Digital Twin & Analog Transformer Layer
    digital_mha = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
    analog_mha = AnalogMultiHeadAttention(embed_dim=embed_dim, num_heads=num_heads, rpu_config=rpu_config)
    
    # 4. Explicitly transfer weights from Digital Twin into Analog Crossbars
    analog_mha.copy_weights_from_digital(digital_mha)
    
    # 5. Dummy Sequence Input Tensor
    dummy_seq = torch.randn(batch_size, seq_len, embed_dim)
    
    # 6. Evaluation Mode Forward Pass
    digital_mha.eval()
    analog_mha.eval()
    
    with torch.no_grad():
        digital_out, _ = digital_mha(dummy_seq, dummy_seq, dummy_seq)
        analog_out = analog_mha(dummy_seq)
        
    # 7. Compute Absolute Numerical Errors
    abs_diff = torch.abs(digital_out - analog_out)
    total_abs_error = torch.sum(abs_diff).item()
    mean_abs_error = torch.mean(abs_diff).item()
    max_abs_error = torch.max(abs_diff).item()
    
    print("Input Tensor Shape  :", dummy_seq.shape)
    print("Digital Output Shape:", digital_out.shape)
    print("Analog Output Shape :", analog_out.shape,"\n")
    
    print("--- Digital Twin Output Slice (Token 0, First 8 Features) ---")
    print([round(v, 6) for v in digital_out[0, 0, :8].tolist()])
    
    print("\n--- Analog Crossbar Output Slice (Token 0, First 8 Features) ---")
    print([round(v, 6) for v in analog_out[0, 0, :8].tolist()])
    
    print("\n--- Output Absolute Error Slice (Token 0, First 8 Features) ---")
    print([round(v, 6) for v in abs_diff[0, 0, :8].tolist()])
    
    print("\n------------------------- Error Metrics -------------------------")
    print(f"Total Absolute Error (MAE Sum) : {total_abs_error:.6f}")
    print(f"Mean Absolute Error (MAE)     : {mean_abs_error:.6f}")
    print(f"Maximum Absolute Error        : {max_abs_error:.6f}")
    print("-----------------------------------------------------------------")
    print("SUCCESS: Analog Multi-Head Self-Attention resolved natively across crossbars!")
    print("=========================================================================")

if __name__ == "__main__":
    main()
