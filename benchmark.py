#!/usr/bin/env python3
"""
Benchmark script for MLX models
Measures inference speed, throughput, and latency
"""

import time
import mlx.core as mx
from mlx_lm import load, generate, stream_generate
import argparse
from pathlib import Path


def benchmark_generation(model, tokenizer, prompt: str, max_tokens: int = 100, num_runs: int = 3):
    """Benchmark a single generation with detailed metrics"""
    results = []

    for run in range(num_runs):
        # Tokenize prompt
        tokens = tokenizer.encode(prompt)
        prompt_tokens = len(tokens)

        # Warm up GPU/cache
        if run == 0:
            _ = generate(model, tokenizer, prompt=prompt, max_tokens=10, verbose=False)

        # Time generation
        start_time = time.perf_counter()

        response = generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            verbose=False
        )

        end_time = time.perf_counter()

        # Calculate metrics
        output_tokens = len(tokenizer.encode(response)) - prompt_tokens
        total_time = end_time - start_time
        tokens_per_sec = output_tokens / total_time if total_time > 0 else 0

        results.append({
            'run': run + 1,
            'prompt_tokens': prompt_tokens,
            'output_tokens': output_tokens,
            'total_time': total_time,
            'tokens_per_sec': tokens_per_sec,
            'response': response
        })

    return results


def benchmark_streaming(model, tokenizer, prompt: str, max_tokens: int = 100):
    """Benchmark streaming generation to measure TTFT and token-by-token latency"""
    prompt_tokens = len(tokenizer.encode(prompt))

    # Start generation
    start_time = time.perf_counter()
    first_token_time = None
    token_times = []
    last_time = start_time

    output_tokens = 0
    generated_text = ""

    # Streaming generation
    for text in stream_generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=max_tokens
    ):
        current_time = time.perf_counter()

        if first_token_time is None:
            first_token_time = current_time - start_time
        else:
            token_times.append(current_time - last_time)

        generated_text = text
        output_tokens += 1
        last_time = current_time

    end_time = time.perf_counter()
    total_time = end_time - start_time

    return {
        'prompt_tokens': prompt_tokens,
        'output_tokens': output_tokens,
        'total_time': total_time,
        'ttft': first_token_time if first_token_time else 0,
        'avg_token_latency': sum(token_times) / len(token_times) if token_times else 0,
        'tokens_per_sec': output_tokens / total_time if total_time > 0 else 0
    }


def print_results(results, test_name):
    """Pretty print benchmark results"""
    print(f"\n{'='*70}")
    print(f"  {test_name}")
    print(f"{'='*70}")

    if isinstance(results, list):
        # Multiple runs
        for r in results:
            print(f"\nRun {r['run']}:")
            print(f"  Prompt tokens:     {r['prompt_tokens']}")
            print(f"  Generated tokens:  {r['output_tokens']}")
            print(f"  Total time:        {r['total_time']:.3f}s")
            print(f"  Throughput:        {r['tokens_per_sec']:.2f} tokens/s")

        # Calculate averages (excluding warmup run)
        if len(results) > 1:
            avg_tokens_per_sec = sum(r['tokens_per_sec'] for r in results[1:]) / (len(results) - 1)
            avg_time = sum(r['total_time'] for r in results[1:]) / (len(results) - 1)
            print(f"\n{'─'*70}")
            print(f"Average (excluding warmup):")
            print(f"  Throughput:        {avg_tokens_per_sec:.2f} tokens/s")
            print(f"  Time per run:      {avg_time:.3f}s")
    else:
        # Streaming results
        r = results
        print(f"  Prompt tokens:     {r['prompt_tokens']}")
        print(f"  Generated tokens:  {r['output_tokens']}")
        print(f"  Total time:        {r['total_time']:.3f}s")
        print(f"  TTFT:              {r['ttft']*1000:.2f}ms")
        print(f"  Avg token latency: {r['avg_token_latency']*1000:.2f}ms")
        print(f"  Throughput:        {r['tokens_per_sec']:.2f} tokens/s")


def main():
    parser = argparse.ArgumentParser(description="Benchmark MLX model inference speed")
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to MLX model directory"
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Number of runs per test (default: 3)"
    )

    args = parser.parse_args()

    model_path = Path(args.model_path)
    if not model_path.exists():
        print(f"Error: Model path does not exist: {model_path}")
        return

    print(f"\n{'='*70}")
    print(f"  MLX Model Benchmark")
    print(f"{'='*70}")
    print(f"Model: {model_path.name}")
    print(f"Path:  {model_path}")
    print(f"Runs:  {args.runs}")

    # Load model
    print(f"\nLoading model... ", end="", flush=True)
    load_start = time.perf_counter()
    model, tokenizer = load(str(model_path))
    load_time = time.perf_counter() - load_start
    print(f"Done! ({load_time:.2f}s)")

    # Test prompts with varying lengths
    test_cases = [
        {
            "name": "Short Code Generation (50 tokens)",
            "prompt": "Write a Python function to calculate fibonacci numbers:",
            "max_tokens": 50
        },
        {
            "name": "Medium Code Generation (150 tokens)",
            "prompt": "Write a Python class for a binary search tree with insert, search, and delete methods:",
            "max_tokens": 150
        },
        {
            "name": "Long Code Generation (300 tokens)",
            "prompt": "Write a complete Python web scraper using requests and BeautifulSoup that extracts article titles and links from a news website, handles errors, and saves results to a JSON file:",
            "max_tokens": 300
        }
    ]

    # Run benchmarks
    for test in test_cases:
        results = benchmark_generation(
            model,
            tokenizer,
            test["prompt"],
            max_tokens=test["max_tokens"],
            num_runs=args.runs
        )
        print_results(results, test["name"])

    # Streaming benchmark
    print(f"\n{'='*70}")
    print("  Streaming Benchmark (TTFT & Token Latency)")
    print(f"{'='*70}")
    print("\nRunning streaming test...")
    streaming_results = benchmark_streaming(
        model,
        tokenizer,
        "Write a Python function to sort a list:",
        max_tokens=100
    )
    print_results(streaming_results, "Streaming Generation")

    # Summary
    print(f"\n{'='*70}")
    print("  Summary")
    print(f"{'='*70}")
    print(f"Model loaded successfully in {load_time:.2f}s")
    print(f"All benchmarks completed!")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
