#!/usr/bin/env python3
"""vLLM throughput benchmark for AMD ROCm."""
import time
import argparse
import json

def benchmark_vllm(model_name, num_prompts, max_tokens):
    try:
        from vllm import LLM, SamplingParams
        llm = LLM(model=model_name, tensor_parallel_size=1, dtype="float16")
        prompts = [f"Write a detailed analysis of topic {i}" for i in range(num_prompts)]
        sampling = SamplingParams(max_tokens=max_tokens, temperature=0.7)
        start = time.time()
        outputs = llm.generate(prompts, sampling)
        elapsed = time.time() - start
        total_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
        print(f"Model: {model_name}")
        print(f"Prompts: {num_prompts}")
        print(f"Total tokens: {total_tokens}")
        print(f"Time: {elapsed:.2f}s")
        print(f"Throughput: {total_tokens/elapsed:.2f} tok/s")
        print(f"Avg latency: {elapsed/num_prompts*1000:.2f} ms")
        return {"throughput": total_tokens/elapsed, "latency": elapsed/num_prompts*1000}
    except ImportError:
        print("vLLM not installed. Install: pip install vllm")
        return None

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="meta-llama/Llama-3-8B")
    parser.add_argument("--num-prompts", type=int, default=100)
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()
    result = benchmark_vllm(args.model, args.num_prompts, args.max_tokens)
    if result:
        with open("benchmark_results.json", "w") as f:
            json.dump(result, f, indent=2)
