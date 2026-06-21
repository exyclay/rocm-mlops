# ROCm JAX Training

JAX/Flax training pipeline optimized for AMD ROCm GPUs.

## Features
- Multi-GPU training on MI250X/MI300X
- Automatic mixed precision (AMP)
- Gradient accumulation
- Checkpoint management

## Requirements
- AMD ROCm 5.7+
- Python 3.10+
- JAX 0.4+

## Quick Start
```bash
pip install jax[rocm] flax optuna
python train.py --config configs/base.yaml
```