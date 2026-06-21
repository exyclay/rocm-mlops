# ROCm Quantization

Model quantization toolkit for AMD ROCm GPUs.

## Supported Methods
- GPTQ (INT4)
- AWQ (INT4)
- SmoothQuant (INT8)
- FP8 (MI300X)

## Usage
```bash
python quantize.py --model meta-llama/Llama-3-8B --method gptq --bits 4
python inference.py --model quantized/ --prompt 'Hello world'
```