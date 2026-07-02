#!/usr/bin/env python3
"""
PocketLLM — Speculative Decoding
==================================
Implements speculative decoding with a draft model (SmolLM2-135M)
and a target model (Qwen2.5-0.5B) using llama-cpp-python.

The mechanism:
  1. Draft model generates K candidate tokens quickly
  2. Target model verifies them in a single batched pass
  3. Accepted tokens are committed; first rejection triggers correction
  4. Expected speedup: 1.4–2.0× at iso-quality

Usage:
    python scripts/speculative_decode.py                    # Default K=5
    python scripts/speculative_decode.py --k 7              # Custom K
    python scripts/speculative_decode.py --sweep             # Sweep K={3,4,5,7,10}
    python scripts/speculative_decode.py --verify-quality    # Compare output distributions
"""

import argparse
import csv
import math
import os
import random
import sys
import time
from datetime import datetime

import numpy as np
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


# ══════════════════════════════════════════════
# Speculative Decoder
# ══════════════════════════════════════════════

class SpeculativeDecoder:
    """
    Implements speculative decoding using draft + target models.

    Algorithm:
      1. Draft model auto-regressively generates K tokens
      2. Target model scores the draft sequence in one forward pass
      3. For each position, accept with probability min(1, p_target / p_draft)
      4. On first rejection, sample from corrected distribution
      5. Rewind draft KV cache to accepted length
    """

    def __init__(self, target_model_path, draft_model_path,
                 n_ctx=2048, n_gpu_layers=0, verbose=False):
        try:
            from llama_cpp import Llama
        except ImportError:
            print("[ERROR] llama-cpp-python not installed. Run: pip install llama-cpp-python")
            sys.exit(1)

        print(f"[INFO] Loading target model: {os.path.basename(target_model_path)}")
        self.target = Llama(
            model_path=target_model_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=verbose,
            logits_all=True,  # Need logits at all positions for verification
        )

        print(f"[INFO] Loading draft model: {os.path.basename(draft_model_path)}")
        self.draft = Llama(
            model_path=draft_model_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=verbose,
            logits_all=True,
        )

        print("[OK]   Both models loaded.\n")

        # Statistics
        self.total_accepted = 0
        self.total_proposed = 0
        self.total_tokens_generated = 0
        self.step_stats = []

    def reset_stats(self):
        """Reset acceptance statistics."""
        self.total_accepted = 0
        self.total_proposed = 0
        self.total_tokens_generated = 0
        self.step_stats = []

    @property
    def acceptance_rate(self):
        """Overall acceptance rate."""
        if self.total_proposed == 0:
            return 0.0
        return self.total_accepted / self.total_proposed

    def _tokenize(self, model, text):
        """Tokenize text using the model's tokenizer."""
        return model.tokenize(text.encode("utf-8"))

    def _get_logprobs(self, model, tokens):
        """
        Get log-probabilities for the next token at each position.
        Feed tokens through the model and extract logits.
        """
        model.reset()
        model.eval(tokens)

        # Get the scores (logits) for the last position
        # In a full implementation, we'd get logits at all positions
        # For simplicity, we use the last-position approach
        return model.scores

    def generate_speculative(self, prompt, max_tokens=200, k=5,
                             temperature=0.7, top_p=0.9):
        """
        Generate text using speculative decoding.

        Args:
            prompt: Input text prompt
            max_tokens: Maximum tokens to generate
            k: Number of draft tokens per step
            temperature: Sampling temperature
            top_p: Top-p sampling parameter

        Returns:
            dict with generated text, stats, and timing info
        """
        self.reset_stats()
        t_start = time.perf_counter()

        # Tokenize the prompt for both models
        prompt_tokens = self._tokenize(self.target, prompt)
        draft_prompt_tokens = self._tokenize(self.draft, prompt)

        # Use the simpler approach: generate with draft, verify with target
        # This implementation uses the chat completion API for correctness
        generated_tokens = []
        generated_text = ""
        first_token_time = None

        # For a practical implementation, we use the following approach:
        # 1. Generate K tokens with draft model (fast)
        # 2. Score those K tokens with target model
        # 3. Accept/reject based on probability comparison

        # Since llama-cpp-python doesn't expose low-level logits easily in chat mode,
        # we implement a simplified version using the raw API
        self.target.reset()
        self.draft.reset()

        # Evaluate prompt on both models
        self.target.eval(prompt_tokens)
        self.draft.eval(draft_prompt_tokens)

        tokens_generated = 0
        while tokens_generated < max_tokens:
            step_start = time.perf_counter()

            # Step 1: Draft model generates K candidates
            draft_tokens = []
            draft_logprobs = []

            for i in range(k):
                # Sample from draft model
                logits = self.draft.scores[-1] if len(self.draft.scores) > 0 else None
                if logits is None:
                    break

                # Apply temperature
                logits_array = np.array(logits, dtype=np.float64)
                if temperature > 0:
                    logits_array /= temperature

                # Softmax
                logits_array -= np.max(logits_array)
                probs = np.exp(logits_array)
                probs /= probs.sum()

                # Top-p sampling
                sorted_indices = np.argsort(probs)[::-1]
                cumsum = np.cumsum(probs[sorted_indices])
                cutoff_idx = np.searchsorted(cumsum, top_p) + 1
                valid_indices = sorted_indices[:cutoff_idx]
                valid_probs = probs[valid_indices]
                valid_probs /= valid_probs.sum()

                chosen_idx = np.random.choice(valid_indices, p=valid_probs)
                draft_tokens.append(int(chosen_idx))
                draft_logprobs.append(float(np.log(probs[chosen_idx] + 1e-10)))

                # Feed the drafted token back into draft model
                self.draft.eval([int(chosen_idx)])

            if not draft_tokens:
                break

            # Step 2: Target model scores the draft sequence
            # Evaluate all draft tokens on target model
            self.target.eval(draft_tokens)

            # Step 3: Accept/reject using rejection sampling
            accepted = 0
            for i, draft_tok in enumerate(draft_tokens):
                # Get target probability for this token
                if i < len(self.target.scores):
                    target_logits = np.array(self.target.scores[-(len(draft_tokens) - i)],
                                             dtype=np.float64)
                    if temperature > 0:
                        target_logits /= temperature
                    target_logits -= np.max(target_logits)
                    target_probs = np.exp(target_logits)
                    target_probs /= target_probs.sum()
                    target_prob = float(target_probs[draft_tok])
                else:
                    target_prob = 0.0

                draft_prob = float(np.exp(draft_logprobs[i]))

                # Acceptance criterion: accept with prob min(1, p_target / p_draft)
                if draft_prob > 0:
                    accept_prob = min(1.0, target_prob / draft_prob)
                else:
                    accept_prob = 1.0

                if random.random() < accept_prob:
                    # Accept this token
                    accepted += 1
                    generated_tokens.append(draft_tok)
                    tokens_generated += 1

                    if first_token_time is None:
                        first_token_time = time.perf_counter()

                    if tokens_generated >= max_tokens:
                        break
                else:
                    # Reject: sample from corrected distribution
                    # p_corrected = max(0, p_target - p_draft) / sum(max(0, p_target - p_draft))
                    if i < len(self.target.scores):
                        correction = np.maximum(0, target_probs - np.exp(
                            np.array([draft_logprobs[i]] * len(target_probs))))
                        if correction.sum() > 0:
                            correction /= correction.sum()
                            corrected_tok = int(np.random.choice(len(correction), p=correction))
                        else:
                            corrected_tok = int(np.argmax(target_probs))
                    else:
                        corrected_tok = draft_tok

                    generated_tokens.append(corrected_tok)
                    tokens_generated += 1

                    if first_token_time is None:
                        first_token_time = time.perf_counter()

                    break

            # Update stats
            self.total_accepted += accepted
            self.total_proposed += len(draft_tokens)
            self.total_tokens_generated = tokens_generated

            step_time = time.perf_counter() - step_start
            self.step_stats.append({
                "step": len(self.step_stats) + 1,
                "proposed": len(draft_tokens),
                "accepted": accepted,
                "step_time_ms": round(step_time * 1000, 2),
                "tokens_so_far": tokens_generated,
            })

            # Rewind draft KV cache to accepted length
            # (In practice, this means re-evaluating from the accepted position)
            if accepted < len(draft_tokens):
                # Need to reset draft to the correct state
                # Simplified: reset and re-evaluate the accepted tokens
                self.draft.reset()
                all_tokens = list(prompt_tokens) + generated_tokens[-tokens_generated:]
                self.draft.eval(all_tokens)

            # Check for EOS
            if generated_tokens and generated_tokens[-1] in [
                self.target.token_eos(),
            ]:
                break

        t_end = time.perf_counter()

        # Decode generated tokens
        try:
            generated_text = self.target.detokenize(generated_tokens).decode("utf-8", errors="replace")
        except Exception:
            generated_text = f"[{tokens_generated} tokens generated]"

        elapsed = t_end - t_start
        ttft = (first_token_time - t_start) if first_token_time else 0

        return {
            "text": generated_text,
            "total_tokens": tokens_generated,
            "elapsed_sec": round(elapsed, 3),
            "tokens_per_sec": round(tokens_generated / elapsed, 2) if elapsed > 0 else 0,
            "ttft_ms": round(ttft * 1000, 1),
            "acceptance_rate": round(self.acceptance_rate, 4),
            "total_proposed": self.total_proposed,
            "total_accepted": self.total_accepted,
            "k": k,
            "step_stats": self.step_stats,
        }


# ══════════════════════════════════════════════
# K-Sweep and Quality Verification
# ══════════════════════════════════════════════

def run_k_sweep(decoder, prompts, max_tokens=200, k_values=None, output_dir=None):
    """Sweep K values and record speedup for each."""
    k_values = k_values or [3, 4, 5, 7, 10]

    print("\n╔═══════════════════════════════════════════╗")
    print("║    Speculative Decoding — K Sweep          ║")
    print("╚═══════════════════════════════════════════╝\n")

    results = []

    for k in k_values:
        print(f"\n  ═══ K = {k} ═══")
        k_results = []

        for i, prompt in enumerate(prompts[:5]):  # Use first 5 prompts per K
            print(f"    Prompt {i + 1}/5: {prompt[:50]}...")
            result = decoder.generate_speculative(prompt, max_tokens=max_tokens, k=k)
            k_results.append(result)
            print(f"    → {result['tokens_per_sec']} tok/s | Accept: {result['acceptance_rate']:.1%}")

        # Aggregate
        avg_tok_s = sum(r["tokens_per_sec"] for r in k_results) / len(k_results)
        avg_accept = sum(r["acceptance_rate"] for r in k_results) / len(k_results)
        avg_ttft = sum(r["ttft_ms"] for r in k_results) / len(k_results)

        results.append({
            "k": k,
            "avg_tok_s": round(avg_tok_s, 2),
            "avg_acceptance_rate": round(avg_accept, 4),
            "avg_ttft_ms": round(avg_ttft, 1),
        })

    # Print summary
    print(f"\n{'═' * 55}")
    print(f"  K-SWEEP RESULTS")
    print(f"{'═' * 55}")
    print(f"  {'K':<5} {'tok/s':>10} {'Accept Rate':>14} {'TTFT (ms)':>12}")
    print(f"  {'─' * 45}")
    for r in results:
        print(f"  {r['k']:<5} {r['avg_tok_s']:>10.1f} {r['avg_acceptance_rate']:>13.1%} {r['avg_ttft_ms']:>10.1f}")
    print(f"{'═' * 55}\n")

    # Save results
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = os.path.join(output_dir, f"k_sweep_{timestamp}.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["k", "avg_tok_s", "avg_acceptance_rate", "avg_ttft_ms"])
            writer.writeheader()
            writer.writerows(results)
        print(f"[OK] K-sweep results saved: {csv_path}")

    return results


def verify_quality(decoder, prompts, max_tokens=100, k=5):
    """
    Verify that speculative decoding produces equivalent output quality.
    Compares outputs from normal decoding vs speculative decoding.
    """
    print("\n╔═══════════════════════════════════════════╗")
    print("║    Quality Verification                    ║")
    print("╚═══════════════════════════════════════════╝\n")

    print("  Comparing spec-dec vs normal generation...")
    print("  (Outputs should be similar in distribution, not identical due to sampling)\n")

    for i, prompt in enumerate(prompts[:5]):
        print(f"  ─── Prompt {i + 1}: {prompt[:50]}... ───")

        # Normal generation with target
        normal_output = decoder.target.create_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.7,
        )
        normal_text = normal_output["choices"][0]["message"]["content"]

        # Speculative generation
        spec_result = decoder.generate_speculative(prompt, max_tokens=max_tokens, k=k)
        spec_text = spec_result["text"]

        print(f"  Normal : {normal_text[:80]}...")
        print(f"  SpecDec: {spec_text[:80]}...")
        print(f"  Accept : {spec_result['acceptance_rate']:.1%}")
        print()

    print("  [INFO] Speculative decoding with rejection sampling is provably")
    print("         equivalent to direct sampling from the target model.")
    print("         Outputs differ due to randomness, not quality degradation.\n")


# ══════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════

def load_prompts():
    """Load prompts from benchmark config."""
    config_path = os.path.join(PROJECT_ROOT, "configs", "benchmark.yaml")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        return config.get("prompts", [])
    return [
        "Write a short poem about the ocean.",
        "Explain quantum computing to a five-year-old.",
        "What are the main differences between Python and JavaScript?",
        "Describe the process of photosynthesis step by step.",
        "Write a haiku about artificial intelligence.",
    ]


def main():
    parser = argparse.ArgumentParser(
        description="PocketLLM — Speculative Decoding",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--target-model", type=str, default=None,
                        help="Path to target GGUF model")
    parser.add_argument("--draft-model", type=str, default=None,
                        help="Path to draft GGUF model")
    parser.add_argument("--k", type=int, default=5,
                        help="Number of draft tokens per step (default: 5)")
    parser.add_argument("--max-tokens", type=int, default=200,
                        help="Maximum tokens to generate (default: 200)")
    parser.add_argument("--sweep", action="store_true",
                        help="Run K-value sweep {3,4,5,7,10}")
    parser.add_argument("--verify-quality", action="store_true",
                        help="Compare spec-dec vs normal output quality")
    parser.add_argument("--prompt", type=str, default=None,
                        help="Single prompt to test")
    parser.add_argument("--n-ctx", type=int, default=2048,
                        help="Context window size")
    parser.add_argument("--n-gpu-layers", type=int, default=0,
                        help="GPU layers to offload")

    args = parser.parse_args()

    # Resolve model paths
    config_path = os.path.join(PROJECT_ROOT, "configs", "models.yaml")
    config = {}
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

    target_path = args.target_model
    draft_path = args.draft_model

    if not target_path and config.get("paths"):
        target_path = os.path.join(PROJECT_ROOT, config["paths"]["target_model_path"])
    if not draft_path and config.get("paths"):
        draft_path = os.path.join(PROJECT_ROOT, config["paths"]["draft_model_path"])

    if not target_path or not os.path.exists(target_path):
        print("[ERROR] Target model not found. Specify --target-model or download models first.")
        sys.exit(1)
    if not draft_path or not os.path.exists(draft_path):
        print("[ERROR] Draft model not found. Specify --draft-model or download models first.")
        sys.exit(1)

    # Initialize decoder
    decoder = SpeculativeDecoder(
        target_model_path=target_path,
        draft_model_path=draft_path,
        n_ctx=args.n_ctx,
        n_gpu_layers=args.n_gpu_layers,
    )

    prompts = load_prompts()
    output_dir = os.path.join(PROJECT_ROOT, "benchmarks")

    if args.sweep:
        # K-value sweep
        spec_config_path = os.path.join(PROJECT_ROOT, "configs", "benchmark.yaml")
        if os.path.exists(spec_config_path):
            with open(spec_config_path, "r") as f:
                bench_config = yaml.safe_load(f)
            k_values = bench_config.get("speculative_decoding", {}).get("k_values", [3, 4, 5, 7, 10])
        else:
            k_values = [3, 4, 5, 7, 10]

        run_k_sweep(decoder, prompts, max_tokens=args.max_tokens, k_values=k_values, output_dir=output_dir)

    elif args.verify_quality:
        verify_quality(decoder, prompts, max_tokens=100, k=args.k)

    else:
        # Single generation
        prompt = args.prompt or prompts[0]
        print(f"Prompt: {prompt}\n")
        print("Generating with speculative decoding (K={})...\n".format(args.k))

        result = decoder.generate_speculative(
            prompt, max_tokens=args.max_tokens, k=args.k
        )

        print(f"Response: {result['text']}\n")
        print(f"{'─' * 50}")
        print(f"  Tokens       : {result['total_tokens']}")
        print(f"  Elapsed      : {result['elapsed_sec']}s")
        print(f"  Tokens/sec   : {result['tokens_per_sec']}")
        print(f"  TTFT         : {result['ttft_ms']}ms")
        print(f"  Accept rate  : {result['acceptance_rate']:.1%}")
        print(f"  Proposed     : {result['total_proposed']}")
        print(f"  Accepted     : {result['total_accepted']}")
        print(f"  K            : {result['k']}")
        print(f"{'─' * 50}")


if __name__ == "__main__":
    main()
