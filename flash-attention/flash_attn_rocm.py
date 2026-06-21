#!/usr/bin/env python3
"""Flash Attention for AMD ROCm - PyTorch implementation."""
import torch
import torch.nn.functional as F
import math

def flash_attention_rocm(q, k, v, causal=False):
    """Memory-efficient attention for AMD GPUs."""
    batch, heads, seq_len, dim = q.shape
    scale = 1.0 / math.sqrt(dim)
    
    # Chunked attention to save memory
    chunk_size = min(seq_len, 2048)
    output = torch.zeros_like(q)
    
    for i in range(0, seq_len, chunk_size):
        end = min(i + chunk_size, seq_len)
        q_chunk = q[:, :, i:end, :]
        
        attn = torch.matmul(q_chunk, k.transpose(-2, -1)) * scale
        
        if causal:
            mask = torch.triu(torch.ones(end - i, seq_len, device=q.device), diagonal=seq_len - end + i).bool()
            attn.masked_fill_(mask, float('-inf'))
        
        attn = F.softmax(attn, dim=-1)
        output[:, :, i:end, :] = torch.matmul(attn, v)
    
    return output

class FlashAttentionRoCM(torch.nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.dim = dim
        self.head_dim = dim // heads
        self.qkv = torch.nn.Linear(dim, dim * 3)
        self.out = torch.nn.Linear(dim, dim)
    
    def forward(self, x, causal=False):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = flash_attention_rocm(q, k, v, causal)
        return self.out(out.transpose(1, 2).reshape(B, N, C))

if __name__ == "__main__":
    attn = FlashAttentionRoCM(768, 12).cuda()
    x = torch.randn(2, 512, 768).cuda()
    out = attn(x)
    print(f"Input: {x.shape} -> Output: {out.shape}")
    print("Flash Attention ROCm: OK")
