# ROCm Flash Attention

Flash Attention v2 implementation for AMD ROCm GPUs.

## Features
- HIP kernels for MI250X/MI300X
- Memory-efficient attention
- Causal & non-causal modes
- PyTorch integration

## Install
```bash
pip install -e .
python -c 'import flash_attn_rocm; print("OK")'
```