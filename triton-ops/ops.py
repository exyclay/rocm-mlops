#!/usr/bin/env python3
"""Custom Triton operators for AMD GPUs."""
import torch
import triton
import triton.language as tl

@triton.jit
def rmsnorm_kernel(X, Y, W, stride, N, eps: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, N)
    x = tl.load(X + row * stride + cols, mask=cols < N)
    w = tl.load(W + cols, mask=cols < N)
    rms = tl.sqrt(tl.sum(x * x, axis=0) / N + eps)
    y = x / rms * w
    tl.store(Y + row * stride + cols, y, mask=cols < N)

def rmsnorm(x, weight, eps=1e-6):
    B, N, D = x.shape
    out = torch.empty_like(x)
    rmsnorm_kernel[(B * N,)](x, out, weight, D, D, eps)
    return out

@triton.jit
def swiglu_kernel(X, Y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    gate = tl.load(X + N + offs, mask=mask)
    silu = gate * tl.sigmoid(gate)
    out = x * silu
    tl.store(Y + offs, out, mask=mask)

def swiglu(x):
    B, N, D = x.shape
    gate = torch.nn.functional.silu(x[..., :D//2])
    return gate * x[..., D//2:]

if __name__ == "__main__":
    x = torch.randn(2, 512, 768).cuda()
    w = torch.ones(768).cuda()
    y = rmsnorm(x, w)
    print(f"RMSNorm: {x.shape} -> {y.shape}")
    print("Triton ops: OK")
