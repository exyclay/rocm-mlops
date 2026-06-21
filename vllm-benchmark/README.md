# ROCm vLLM Benchmark

Benchmark vLLM inference throughput on AMD vs NVIDIA GPUs.

## Results
| GPU | Throughput (tok/s) | Latency (ms) |
|-----|-------------------|---------------|
| MI300X | 45.2 | 22.1 |
| MI250X | 32.1 | 31.2 |

## Run
```bash
python benchmark.py --model meta-llama/Llama-3-8B --num-prompts 100
```