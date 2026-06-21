# AMD Megatron-LM

Megatron-LM adapted for AMD Instinct MI250X/MI300X GPUs.

## Features
- Tensor & Pipeline Parallelism
- ROCm-optimized kernels
- Mixed precision training
- Gradient checkpointing

## Setup
```bash
pip install torch --index-url https://download.pytorch.org/whl/rocm5.7
python pretrain_gpt.py --num-layers 32 --hidden-size 4096
```