# ROCm MLOps Toolkit

Complete MLOps toolkit optimized for AMD ROCm GPUs (MI250X/MI300X). Includes quantization, custom operators, training frameworks, and benchmarking.

## 🚀 Components

### [Quantization](./quantization/)
GPTQ, AWQ, SmoothQuant for AMD GPUs. INT4/INT8 inference with ROCm-optimized kernels.

### [Triton Operators](./triton-ops/)
Custom Triton operators: Fused LayerNorm, RMSNorm, SwiGLU, Rotary Embedding.

### [Flash Attention](./flash-attention/)
Flash Attention v2 for AMD ROCm. HIP kernels for MI250X/MI300X.

### [DeepSpeed ZeRO](./deepspeed-zero/)
DeepSpeed ZeRO Stage 1/2/3 with ROCm optimizations and CPU/NVMe offloading.

### [vLLM Benchmark](./vllm-benchmark/)
Throughput benchmarks comparing MI300X vs H100 with vLLM.

### [Megatron-LM](./megatron-lm/)
Megatron-LM for AMD Instinct GPUs. Tensor & Pipeline Parallelism.

### [JAX Training](./jax-training/)
JAX/Flax training on ROCm with multi-GPU support and gradient accumulation.

## ⚡ Quick Start

```bash
# Install ROCm
sudo apt install rocm-hip-sdk

# Clone
git clone https://github.com/exyclay/rocm-mlops.git
cd rocm-mlops

# Run benchmark
python vllm-benchmark/benchmark.py --model meta-llama/Llama-3-8B

# Quantize a model
python quantization/quantize.py --model meta-llama/Llama-3-8B --method gptq --bits 4
```

## 📊 Supported GPUs

| GPU | Status | Notes |
|-----|--------|-------|
| MI300X | ✅ Full | Best performance |
| MI250X | ✅ Full | Production ready |
| MI210 | ✅ Partial | Some features limited |
| MI100 | ⚠️ Experimental | Legacy support |

## 🛠️ Requirements

- AMD ROCm 5.7+
- Python 3.10+
- PyTorch 2.0+ (ROCm)
- Triton 2.1+

## 📄 License

MIT
