#!/usr/bin/env python3
"""
PocketLLM — Benchmark Harness
===============================
Measures four key metrics during LLM inference:
  1. Tokens/second (rolling window)
  2. Time-to-first-token (TTFT)
  3. Peak RSS memory
  4. Per-token latency distribution

Outputs timestamped CSV files to benchmarks/ directory.

Usage:
    python scripts/benchmark.py                                  # Default benchmark
    python scripts/benchmark.py --model models/custom.gguf       # Custom model
    python scripts/benchmark.py --runs 5 --tokens 500            # 5 runs, 500 tokens each
    python scripts/benchmark.py --config-name Q4-CPU             # Label for this config
"""

import argparse
import csv
import os
import sys
import time
from collections import deque
from datetime import datetime

import psutil
import yaml

# ──────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


# ══════════════════════════════════════════════
# Metric Collectors
# ══════════════════════════════════════════════

class MetricsCollector:
    """Collects and logs inference metrics in real-time."""

    def __init__(self, rolling_window_sec=5.0):
        self.rolling_window_sec = rolling_window_sec
        self.token_timestamps = deque()
        self.per_token_latencies = []
        self.start_time = None
        self.first_token_time = None
        self.last_token_time = None
        self.total_tokens = 0
        self.peak_rss_kb = 0
        self.timeline = []  # (elapsed_sec, tok_s, rss_kb)
        self._process = psutil.Process()
        self._last_measure_time = 0
        self._measure_interval = 1.0  # seconds

    def start(self):
        """Called at the start of generation."""
        self.start_time = time.perf_counter()
        self._update_rss()

    def on_token(self):
        """Called each time a token is emitted."""
        now = time.perf_counter()

        if self.first_token_time is None:
            self.first_token_time = now

        # Track per-token latency
        if self.last_token_time is not None:
            latency = now - self.last_token_time
            self.per_token_latencies.append(latency)

        self.last_token_time = now
        self.total_tokens += 1
        self.token_timestamps.append(now)

        # Prune old timestamps outside rolling window
        cutoff = now - self.rolling_window_sec
        while self.token_timestamps and self.token_timestamps[0] < cutoff:
            self.token_timestamps.popleft()

        # Periodic measurement (every ~1 second)
        if now - self._last_measure_time >= self._measure_interval:
            self._record_timeline(now)
            self._last_measure_time = now

    def finish(self):
        """Called at the end of generation. Returns summary dict."""
        end_time = time.perf_counter()
        self._update_rss()

        elapsed = end_time - self.start_time
        ttft = (self.first_token_time - self.start_time) if self.first_token_time else 0

        # Compute latency stats
        latencies = self.per_token_latencies
        avg_latency = sum(latencies) / len(latencies) if latencies else 0
        p50 = sorted(latencies)[len(latencies) // 2] if latencies else 0
        p95 = sorted(latencies)[int(len(latencies) * 0.95)] if latencies else 0
        p99 = sorted(latencies)[int(len(latencies) * 0.99)] if latencies else 0

        return {
            "total_tokens": self.total_tokens,
            "elapsed_sec": round(elapsed, 3),
            "tokens_per_sec": round(self.total_tokens / elapsed, 2) if elapsed > 0 else 0,
            "ttft_ms": round(ttft * 1000, 1),
            "peak_rss_mb": round(self.peak_rss_kb / 1024, 1),
            "avg_latency_ms": round(avg_latency * 1000, 2),
            "p50_latency_ms": round(p50 * 1000, 2),
            "p95_latency_ms": round(p95 * 1000, 2),
            "p99_latency_ms": round(p99 * 1000, 2),
        }

    def rolling_tok_s(self):
        """Current tokens/sec in the rolling window."""
        if len(self.token_timestamps) < 2:
            return 0.0
        window = self.token_timestamps[-1] - self.token_timestamps[0]
        if window <= 0:
            return 0.0
        return (len(self.token_timestamps) - 1) / window

    def _update_rss(self):
        """Update peak RSS from /proc/self/status (Linux) or psutil."""
        try:
            rss_kb = self._process.memory_info().rss // 1024
            self.peak_rss_kb = max(self.peak_rss_kb, rss_kb)
        except Exception:
            pass

    def _record_timeline(self, now):
        """Record a timeline data point."""
        elapsed = now - self.start_time
        tok_s = self.rolling_tok_s()
        self._update_rss()
        self.timeline.append({
            "elapsed_sec": round(elapsed, 2),
            "tok_s": round(tok_s, 2),
            "rss_mb": round(self.peak_rss_kb / 1024, 1),
            "tokens_so_far": self.total_tokens,
        })


# ══════════════════════════════════════════════
# Benchmark Runner
# ══════════════════════════════════════════════

def load_benchmark_config():
    """Load benchmark configuration."""
    config_path = os.path.join(PROJECT_ROOT, "configs", "benchmark.yaml")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    return {}


def load_model_config():
    """Load model configuration."""
    config_path = os.path.join(PROJECT_ROOT, "configs", "models.yaml")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    return {}


def resolve_model_path(model_arg):
    """Resolve model path from argument or config."""
    if model_arg:
        path = model_arg if os.path.isabs(model_arg) else os.path.join(PROJECT_ROOT, model_arg)
        if os.path.exists(path):
            return path
        print(f"[ERROR] Model not found: {path}")
        sys.exit(1)

    config = load_model_config()
    if config and "paths" in config:
        path = os.path.join(PROJECT_ROOT, config["paths"]["target_model_path"])
        if os.path.exists(path):
            return path

    # Auto-detect
    models_dir = os.path.join(PROJECT_ROOT, "models")
    if os.path.isdir(models_dir):
        gguf_files = sorted([f for f in os.listdir(models_dir) if f.endswith(".gguf")])
        if gguf_files:
            return os.path.join(models_dir, gguf_files[0])

    print("[ERROR] No model found. Run: bash models/download_models.sh")
    sys.exit(1)


def get_prompts(bench_config):
    """Get evaluation prompts from config."""
    if bench_config and "prompts" in bench_config:
        return bench_config["prompts"]

    return [
        "Write a short poem about the ocean.",
        "Explain quantum computing to a five-year-old.",
        "What are the main differences between Python and JavaScript?",
        "Describe the process of photosynthesis step by step.",
        "Write a haiku about artificial intelligence.",
    ]


def run_single_benchmark(llm, prompt, max_tokens=200, temperature=0.7):
    """Run a single benchmark and return metrics."""
    from llama_cpp import Llama

    collector = MetricsCollector(rolling_window_sec=5.0)
    messages = [{"role": "user", "content": prompt}]

    collector.start()

    output = llm.create_chat_completion(
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        stream=True,
    )

    generated_text = ""
    for chunk in output:
        delta = chunk["choices"][0].get("delta", {})
        content = delta.get("content", "")
        if content:
            collector.on_token()
            generated_text += content

    summary = collector.finish()
    summary["prompt"] = prompt[:80]
    summary["response_preview"] = generated_text[:100]
    summary["timeline"] = collector.timeline

    return summary


def save_results(results, config_name, output_dir):
    """Save benchmark results to CSV files."""
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # ─── Summary CSV ───
    summary_path = os.path.join(output_dir, f"bench_{config_name}_{timestamp}.csv")
    fieldnames = [
        "run", "prompt", "total_tokens", "elapsed_sec", "tokens_per_sec",
        "ttft_ms", "peak_rss_mb", "avg_latency_ms", "p50_latency_ms",
        "p95_latency_ms", "p99_latency_ms",
    ]

    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, r in enumerate(results):
            row = {k: r.get(k, "") for k in fieldnames}
            row["run"] = i + 1
            writer.writerow(row)

    print(f"[OK] Summary saved: {summary_path}")

    # ─── Timeline CSV (for time-series plots) ───
    timeline_path = os.path.join(output_dir, f"timeline_{config_name}_{timestamp}.csv")
    with open(timeline_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["run", "elapsed_sec", "tok_s", "rss_mb", "tokens_so_far"])
        writer.writeheader()
        for i, r in enumerate(results):
            for point in r.get("timeline", []):
                row = {"run": i + 1, **point}
                writer.writerow(row)

    print(f"[OK] Timeline saved: {timeline_path}")

    return summary_path, timeline_path


def print_summary(results, config_name):
    """Print a formatted summary table."""
    print(f"\n{'═' * 60}")
    print(f"  BENCHMARK RESULTS — {config_name}")
    print(f"{'═' * 60}\n")

    # Aggregate stats
    tok_s_values = [r["tokens_per_sec"] for r in results]
    ttft_values = [r["ttft_ms"] for r in results]
    rss_values = [r["peak_rss_mb"] for r in results]

    avg_tok_s = sum(tok_s_values) / len(tok_s_values) if tok_s_values else 0
    avg_ttft = sum(ttft_values) / len(ttft_values) if ttft_values else 0
    max_rss = max(rss_values) if rss_values else 0

    print(f"  {'Metric':<25} {'Value':>12}")
    print(f"  {'─' * 40}")
    print(f"  {'Avg tokens/sec':<25} {avg_tok_s:>12.1f}")
    print(f"  {'Avg TTFT (ms)':<25} {avg_ttft:>12.1f}")
    print(f"  {'Peak RSS (MB)':<25} {max_rss:>12.1f}")
    print(f"  {'Total runs':<25} {len(results):>12}")
    print(f"  {'Tokens/run':<25} {results[0]['total_tokens']:>12}" if results else "")

    print(f"\n  Per-run breakdown:")
    print(f"  {'Run':<5} {'tok/s':>8} {'TTFT':>10} {'RSS MB':>10} {'p95 lat':>10}")
    print(f"  {'─' * 45}")
    for i, r in enumerate(results, 1):
        print(f"  {i:<5} {r['tokens_per_sec']:>8.1f} {r['ttft_ms']:>8.1f}ms {r['peak_rss_mb']:>8.1f} {r['p95_latency_ms']:>8.2f}ms")

    print(f"\n{'═' * 60}\n")


# ══════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="PocketLLM Benchmark Harness",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", type=str, default=None,
                        help="Path to GGUF model file")
    parser.add_argument("--config-name", type=str, default="default",
                        help="Name for this benchmark configuration (used in output filenames)")
    parser.add_argument("--runs", type=int, default=3,
                        help="Number of benchmark runs (default: 3)")
    parser.add_argument("--tokens", type=int, default=200,
                        help="Tokens to generate per run (default: 200)")
    parser.add_argument("--n-ctx", type=int, default=2048,
                        help="Context window size (default: 2048)")
    parser.add_argument("--n-gpu-layers", type=int, default=0,
                        help="GPU layers to offload (default: 0)")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Sampling temperature (default: 0.7)")
    parser.add_argument("--cooldown", type=int, default=10,
                        help="Cooldown seconds between runs (default: 10)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for CSVs")

    args = parser.parse_args()

    # Load configs
    bench_config = load_benchmark_config()
    model_path = resolve_model_path(args.model)
    output_dir = args.output_dir or os.path.join(PROJECT_ROOT, "benchmarks")
    prompts = get_prompts(bench_config)

    # Load model
    try:
        from llama_cpp import Llama
    except ImportError:
        print("[ERROR] llama-cpp-python not installed. Run: pip install llama-cpp-python")
        sys.exit(1)

    print("╔═══════════════════════════════════════════╗")
    print("║    PocketLLM — Benchmark Harness           ║")
    print("╚═══════════════════════════════════════════╝\n")

    print(f"  Model       : {os.path.basename(model_path)}")
    print(f"  Config      : {args.config_name}")
    print(f"  Runs        : {args.runs}")
    print(f"  Tokens/run  : {args.tokens}")
    print(f"  GPU layers  : {args.n_gpu_layers}")
    print(f"  Cooldown    : {args.cooldown}s\n")

    llm = Llama(
        model_path=model_path,
        n_ctx=args.n_ctx,
        n_gpu_layers=args.n_gpu_layers,
        verbose=False,
    )

    results = []
    for i in range(args.runs):
        prompt = prompts[i % len(prompts)]
        print(f"  ─── Run {i + 1}/{args.runs} ───")
        print(f"  Prompt: {prompt[:60]}...")

        summary = run_single_benchmark(llm, prompt, max_tokens=args.tokens, temperature=args.temperature)
        results.append(summary)

        print(f"  → {summary['tokens_per_sec']} tok/s | TTFT {summary['ttft_ms']}ms | RSS {summary['peak_rss_mb']}MB")

        if i < args.runs - 1:
            print(f"  Cooling down {args.cooldown}s...")
            time.sleep(args.cooldown)

    # Save and print
    save_results(results, args.config_name, output_dir)
    print_summary(results, args.config_name)


if __name__ == "__main__":
    main()
