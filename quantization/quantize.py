#!/usr/bin/env python3
"""Quantization toolkit for AMD ROCm."""
import torch
import argparse

def quantize_gptq(model_name, bits=4, group_size=128):
    print(f"Loading model: {model_name}")
    print(f"Quantization: GPTQ INT{bits}, group_size={group_size}")
    try:
        from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
        quantize_config = BaseQuantizeConfig(bits=bits, group_size=group_size, desc_act=True)
        model = AutoGPTQForCausalLM.from_pretrained(model_name, quantize_config)
        print("Calibrating...")
        model.quantize(calibration_data=["Sample text for calibration"])
        model.save_quantized(f"quantized_gptq_{bits}bit")
        print("Quantization complete!")
    except ImportError:
        print("auto_gptq not installed. Install: pip install auto-gptq")

def quantize_awq(model_name, bits=4):
    print(f"Loading model: {model_name}")
    print(f"Quantization: AWQ INT{bits}")
    try:
        from awq import AutoAWQForCausalLM
        model = AutoAWQForCausalLM.from_pretrained(model_name)
        model.quantize(tokenizer=None)
        model.save_quantized(f"quantized_awq_{bits}bit")
        print("Quantization complete!")
    except ImportError:
        print("awq not installed. Install: pip install autoawq")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--method", choices=["gptq", "awq"], default="gptq")
    parser.add_argument("--bits", type=int, default=4)
    args = parser.parse_args()
    if args.method == "gptq":
        quantize_gptq(args.model, args.bits)
    else:
        quantize_awq(args.model, args.bits)
