# AMD DeepSpeed ZeRO

DeepSpeed ZeRO optimizer for AMD ROCm GPUs.

## Features
- ZeRO Stage 1/2/3
- CPU offloading
- NVMe offloading
- ROCm-optimized kernels

## Quick Start
```bash
pip install deepspeed
deepspeed --num_gpus=4 train.py --deepspeed_config ds_config.json
```