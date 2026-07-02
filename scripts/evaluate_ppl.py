#!/usr/bin/env python3
"""
PocketLLM — Perplexity Evaluation
====================================
Evaluates model perplexity on WikiText-2 to measure accuracy preservation
after quantization.

Target: ΔPPL < 0.3 between FP16 and Q4_K_M quantized models.

Usage:
    python scripts/evaluate_ppl.py                               # Default model
    python scripts/evaluate_ppl.py --model models/custom.gguf    # Custom model
    python scripts/evaluate_ppl.py --compare                     # FP16 vs Q4 comparison
"""

import argparse
import math
import os
import sys
import time

import numpy as np
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


def load_wikitext2():
    """
    Load WikiText-2 test set for perplexity evaluation.
    Downloads from HuggingFace datasets if not cached.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("[ERROR] 'datasets' not installed. Run: pip install datasets")
        sys.exit(1)

    print("[INFO] Loading WikiText-2 test set...")
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")

    # Concatenate all text, filtering out empty lines and headers
    text = "\n".join([
        line for line in dataset["text"]
        if line.strip() and not line.strip().startswith("=")
    ])

    print(f"[OK]   Loaded {len(text):,} characters ({len(text.split()):,} words)")
    return text


def evaluate_perplexity(model_path, n_ctx=2048, n_gpu_layers=0, stride=512, max_length=None):
    """
    Evaluate perplexity of a GGUF model on WikiText-2.

    Uses a sliding window approach:
      - Split text into chunks of n_ctx tokens
      - For each chunk, compute log-likelihood
      - Average across chunks to get perplexity

    Args:
        model_path: Path to GGUF model file
        n_ctx: Context window size
        n_gpu_layers: GPU layers to offload
        stride: Stride between evaluation windows
        max_length: Max tokens to evaluate (None = all)

    Returns:
        dict with perplexity, avg_nll, and timing info
    """
    try:
        from llama_cpp import Llama
    except ImportError:
        print("[ERROR] llama-cpp-python not installed.")
        sys.exit(1)

    # Load model
    print(f"[INFO] Loading model: {os.path.basename(model_path)}")
    llm = Llama(
        model_path=model_path,
        n_ctx=n_ctx,
        n_gpu_layers=n_gpu_layers,
        verbose=False,
        logits_all=True,  # Need logits at all positions
    )

    # Load test data
    text = load_wikitext2()

    # Tokenize
    print("[INFO] Tokenizing...")
    tokens = llm.tokenize(text.encode("utf-8"))
    total_tokens = len(tokens)

    if max_length:
        tokens = tokens[:max_length]
        print(f"[INFO] Truncated to {max_length:,} tokens")
    else:
        print(f"[INFO] Total tokens: {total_tokens:,}")

    # Evaluate perplexity using sliding window
    print(f"[INFO] Evaluating perplexity (ctx={n_ctx}, stride={stride})...")
    t_start = time.perf_counter()

    nlls = []
    n_tokens_evaluated = 0
    num_windows = max(1, (len(tokens) - n_ctx) // stride + 1)

    for i in range(0, len(tokens) - 1, stride):
        window = tokens[i : i + n_ctx]
        if len(window) < 2:
            break

        # Reset and evaluate
        llm.reset()
        llm.eval(window)

        # Get log-likelihoods from logits
        scores = llm.scores
        if len(scores) == 0:
            continue

        # Compute NLL for each position in the window
        for j in range(min(len(scores) - 1, len(window) - 1)):
            if i + j + 1 >= len(tokens):
                break

            logits = np.array(scores[j], dtype=np.float64)
            # Softmax
            logits -= np.max(logits)
            probs = np.exp(logits)
            probs /= probs.sum()

            target_token = window[j + 1] if j + 1 < len(window) else tokens[i + j + 1]
            if target_token < len(probs):
                nll = -np.log(probs[target_token] + 1e-10)
                nlls.append(float(nll))
                n_tokens_evaluated += 1

        # Progress
        progress = min(i + n_ctx, len(tokens)) / len(tokens)
        if len(nlls) > 0:
            current_ppl = math.exp(sum(nlls) / len(nlls))
            print(f"  [{progress:5.1%}] Tokens: {n_tokens_evaluated:,} | Current PPL: {current_ppl:.2f}", end="\r")

        # Limit evaluation to a reasonable amount
        if n_tokens_evaluated >= 5000:
            print(f"\n[INFO] Reached {n_tokens_evaluated:,} tokens, stopping early for time.")
            break

    t_end = time.perf_counter()
    elapsed = t_end - t_start

    if not nlls:
        print("[ERROR] No tokens evaluated. Check model and data.")
        return {"perplexity": float("inf"), "avg_nll": float("inf")}

    avg_nll = sum(nlls) / len(nlls)
    perplexity = math.exp(avg_nll)

    print(f"\n")
    return {
        "model": os.path.basename(model_path),
        "perplexity": round(perplexity, 4),
        "avg_nll": round(avg_nll, 6),
        "tokens_evaluated": n_tokens_evaluated,
        "elapsed_sec": round(elapsed, 1),
        "context_size": n_ctx,
        "stride": stride,
    }


def compare_models(fp16_path, q4_path, n_ctx=2048, n_gpu_layers=0):
    """
    Compare perplexity between FP16 baseline and quantized model.
    Target: ΔPPL < 0.3
    """
    print("╔═══════════════════════════════════════════╗")
    print("║    Perplexity Comparison: FP16 vs Q4       ║")
    print("╚═══════════════════════════════════════════╝\n")

    results = {}

    # FP16 baseline
    if os.path.exists(fp16_path):
        print("━━━ FP16 Baseline ━━━")
        results["fp16"] = evaluate_perplexity(fp16_path, n_ctx, n_gpu_layers, max_length=5000)
        print_ppl_result(results["fp16"])
    else:
        print(f"[WARN] FP16 model not found: {fp16_path}")
        print("       Download with: bash models/download_models.sh --fp16")

    # Q4_K_M quantized
    if os.path.exists(q4_path):
        print("━━━ Q4_K_M Quantized ━━━")
        results["q4"] = evaluate_perplexity(q4_path, n_ctx, n_gpu_layers, max_length=5000)
        print_ppl_result(results["q4"])
    else:
        print(f"[WARN] Q4 model not found: {q4_path}")
        print("       Download with: bash models/download_models.sh --q4")

    # Comparison
    if "fp16" in results and "q4" in results:
        delta = results["q4"]["perplexity"] - results["fp16"]["perplexity"]
        print(f"\n{'═' * 55}")
        print(f"  COMPARISON")
        print(f"{'═' * 55}")
        print(f"  FP16 PPL     : {results['fp16']['perplexity']:.4f}")
        print(f"  Q4_K_M PPL   : {results['q4']['perplexity']:.4f}")
        print(f"  ΔPPL         : {delta:+.4f}")
        print(f"  Target       : ΔPPL < 0.3")
        print(f"  Status       : {'✓ PASS' if abs(delta) < 0.3 else '✗ FAIL'}")
        print(f"{'═' * 55}\n")

    return results


def print_ppl_result(result):
    """Print a single perplexity result."""
    print(f"\n  {'─' * 40}")
    print(f"  Model      : {result['model']}")
    print(f"  Perplexity : {result['perplexity']:.4f}")
    print(f"  Avg NLL    : {result['avg_nll']:.6f}")
    print(f"  Tokens     : {result['tokens_evaluated']:,}")
    print(f"  Time       : {result['elapsed_sec']:.1f}s")
    print(f"  {'─' * 40}\n")


def main():
    parser = argparse.ArgumentParser(
        description="PocketLLM — Perplexity Evaluation on WikiText-2",
    )
    parser.add_argument("--model", type=str, default=None,
                        help="Path to GGUF model to evaluate")
    parser.add_argument("--compare", action="store_true",
                        help="Compare FP16 vs Q4_K_M perplexity")
    parser.add_argument("--fp16-model", type=str, default=None,
                        help="Path to FP16 model (for --compare)")
    parser.add_argument("--q4-model", type=str, default=None,
                        help="Path to Q4 model (for --compare)")
    parser.add_argument("--n-ctx", type=int, default=2048,
                        help="Context window size (default: 2048)")
    parser.add_argument("--n-gpu-layers", type=int, default=0,
                        help="GPU layers to offload")
    parser.add_argument("--max-tokens", type=int, default=5000,
                        help="Max tokens to evaluate (default: 5000)")

    args = parser.parse_args()

    # Load config for model paths
    config_path = os.path.join(PROJECT_ROOT, "configs", "models.yaml")
    config = {}
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

    if args.compare:
        fp16_path = args.fp16_model
        q4_path = args.q4_model

        if not fp16_path and config.get("paths"):
            fp16_path = os.path.join(PROJECT_ROOT, config["paths"].get("target_fp16_path", ""))
        if not q4_path and config.get("paths"):
            q4_path = os.path.join(PROJECT_ROOT, config["paths"].get("target_model_path", ""))

        compare_models(fp16_path, q4_path, n_ctx=args.n_ctx, n_gpu_layers=args.n_gpu_layers)

    else:
        model_path = args.model
        if not model_path and config.get("paths"):
            model_path = os.path.join(PROJECT_ROOT, config["paths"]["target_model_path"])

        if not model_path or not os.path.exists(model_path):
            print("[ERROR] Model not found. Specify --model or download models first.")
            sys.exit(1)

        result = evaluate_perplexity(
            model_path,
            n_ctx=args.n_ctx,
            n_gpu_layers=args.n_gpu_layers,
            max_length=args.max_tokens,
        )
        print_ppl_result(result)

        # Save result
        import csv
        output_dir = os.path.join(PROJECT_ROOT, "benchmarks")
        os.makedirs(output_dir, exist_ok=True)
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = os.path.join(output_dir, f"ppl_{timestamp}.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=result.keys())
            writer.writeheader()
            writer.writerow(result)
        print(f"[OK] Saved: {csv_path}")


if __name__ == "__main__":
    main()
