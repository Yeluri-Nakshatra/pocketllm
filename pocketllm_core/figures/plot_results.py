#!/usr/bin/env python3
"""
PocketLLM — Publication-Quality Plotting
==========================================
Generates all figures for the research report:
  1. Ablation bar chart (tok/s, mJ/token, peak-RSS per config)
  2. Time-series throttling plot (tok/s vs time with temperature overlay)
  3. K-sweep speedup plot (tokens/sec vs K)
  4. Acceptance rate over time
  5. Energy efficiency bar chart
  6. Peak RAM comparison bar chart
  7. Perplexity preservation table

Usage:
    python figures/plot_results.py                          # Plot all available data
    python figures/plot_results.py --ablation bench.csv     # Specific ablation data
    python figures/plot_results.py --k-sweep sweep.csv      # K-sweep data
    python figures/plot_results.py --timeline timeline.csv  # Time-series data
"""

import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES_DIR = os.path.join(PROJECT_ROOT, "figures")
BENCHMARKS_DIR = os.path.join(PROJECT_ROOT, "benchmarks")

# ══════════════════════════════════════════════
# Style Configuration
# ══════════════════════════════════════════════

# Publication-quality style (NeurIPS/MLSys style)
STYLE = {
    "figure.figsize": (8, 5),
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
}

# Color palette (accessible, publication-friendly)
COLORS = {
    "FP16-CPU": "#2196F3",
    "FP16-GPU": "#1565C0",
    "Q4-CPU": "#FF9800",
    "Q4-GPU": "#E65100",
    "Q4-GPU-SpecDec": "#4CAF50",
    "Q4-GPU-SpecDec-NPU": "#8BC34A",
    "default": ["#2196F3", "#FF9800", "#4CAF50", "#F44336", "#9C27B0", "#00BCD4"],
}


def apply_style():
    """Apply publication style to matplotlib."""
    plt.rcParams.update(STYLE)


# ══════════════════════════════════════════════
# Plot Functions
# ══════════════════════════════════════════════

def plot_ablation_bar(data_path=None, output_path=None):
    """
    Generate ablation bar chart showing tok/s across configurations.

    Expected CSV columns: config_name, tokens_per_sec, peak_rss_mb, ttft_ms
    """
    apply_style()

    if data_path and os.path.exists(data_path):
        df = pd.read_csv(data_path)
    else:
        # Demo data for testing the plot
        print("[INFO] Using demo data for ablation plot")
        df = pd.DataFrame({
            "config_name": ["FP16-CPU", "FP16-GPU", "Q4-CPU", "Q4-GPU", "Q4-GPU-SpecDec"],
            "tokens_per_sec": [3.2, 8.5, 5.1, 14.2, 21.5],
            "peak_rss_mb": [1200, 1200, 650, 650, 780],
            "ttft_ms": [450, 180, 320, 120, 95],
        })

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    configs = df["config_name"]
    colors = [COLORS.get(c, "#666") for c in configs]
    x = np.arange(len(configs))

    # tok/s bar chart
    axes[0].bar(x, df["tokens_per_sec"], color=colors, edgecolor="white", linewidth=0.5)
    axes[0].set_ylabel("Tokens/sec ↑")
    axes[0].set_title("Decode Throughput")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(configs, rotation=45, ha="right")

    # Peak RSS bar chart
    axes[1].bar(x, df["peak_rss_mb"], color=colors, edgecolor="white", linewidth=0.5)
    axes[1].set_ylabel("Peak RSS (MB) ↓")
    axes[1].set_title("Memory Usage")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(configs, rotation=45, ha="right")

    # TTFT bar chart
    axes[2].bar(x, df["ttft_ms"], color=colors, edgecolor="white", linewidth=0.5)
    axes[2].set_ylabel("TTFT (ms) ↓")
    axes[2].set_title("Time to First Token")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(configs, rotation=45, ha="right")
    axes[2].axhline(y=400, color="red", linestyle="--", alpha=0.5, label="Target ≤400ms")
    axes[2].legend()

    fig.suptitle("PocketLLM — Ablation Study", fontsize=14, fontweight="bold")
    plt.tight_layout()

    out = output_path or os.path.join(FIGURES_DIR, "ablation_bar.png")
    fig.savefig(out)
    if not output_path:
        fig.savefig(os.path.join(BENCHMARKS_DIR, os.path.basename(out)))
    plt.close()
    print(f"[OK] Saved: {out}")


def plot_timeline(data_path=None, output_path=None):
    """
    Generate time-series plot of tok/s over sustained workload.
    Shows thermal throttling behavior over 5 minutes.

    Expected CSV columns: elapsed_sec, tok_s, rss_mb, [temperature_c]
    """
    apply_style()

    if data_path and os.path.exists(data_path):
        df = pd.read_csv(data_path)
    else:
        # Demo data simulating thermal throttling
        print("[INFO] Using demo data for timeline plot")
        t = np.arange(0, 300, 1)
        # Simulate throttling: starts high, drops after ~120s
        tok_s = 15 * np.exp(-t / 600) + 7 + np.random.normal(0, 0.5, len(t))
        temp = 35 + 40 * (1 - np.exp(-t / 100)) + np.random.normal(0, 0.3, len(t))
        df = pd.DataFrame({"elapsed_sec": t, "tok_s": tok_s, "temperature_c": temp})

    fig, ax1 = plt.subplots(figsize=(10, 5))

    # tok/s on primary y-axis
    color_toks = "#2196F3"
    ax1.set_xlabel("Time (seconds)")
    ax1.set_ylabel("Tokens/sec", color=color_toks)
    ax1.plot(df["elapsed_sec"], df["tok_s"], color=color_toks, linewidth=1.5, alpha=0.8, label="tok/s")
    ax1.tick_params(axis="y", labelcolor=color_toks)
    ax1.set_ylim(bottom=0)

    # Temperature on secondary y-axis (if available)
    if "temperature_c" in df.columns:
        ax2 = ax1.twinx()
        color_temp = "#F44336"
        ax2.set_ylabel("SoC Temperature (°C)", color=color_temp)
        ax2.plot(df["elapsed_sec"], df["temperature_c"], color=color_temp,
                 linewidth=1.5, alpha=0.6, linestyle="--", label="Temperature")
        ax2.tick_params(axis="y", labelcolor=color_temp)
        ax2.axhline(y=70, color=color_temp, linestyle=":", alpha=0.3, label="Throttle threshold (~70°C)")

    ax1.set_title("PocketLLM — Sustained Workload (5 min)", fontsize=13, fontweight="bold")
    ax1.axvline(x=120, color="gray", linestyle=":", alpha=0.3)
    ax1.annotate("Thermal throttling\ntypically begins",
                 xy=(120, ax1.get_ylim()[1] * 0.9), fontsize=9, color="gray", ha="center")

    fig.tight_layout()
    out = output_path or os.path.join(FIGURES_DIR, "timeline_throttling.png")
    fig.savefig(out)
    if not output_path:
        fig.savefig(os.path.join(BENCHMARKS_DIR, os.path.basename(out)))
    plt.close()
    print(f"[OK] Saved: {out}")


def plot_k_sweep(data_path=None, output_path=None):
    """
    Plot tokens/sec and acceptance rate vs speculative decoding K.

    Expected CSV columns: k, avg_tok_s, avg_acceptance_rate
    """
    apply_style()

    if data_path and os.path.exists(data_path):
        df = pd.read_csv(data_path)
    else:
        # Demo data
        print("[INFO] Using demo data for K-sweep plot")
        df = pd.DataFrame({
            "k": [3, 4, 5, 7, 10],
            "avg_tok_s": [16.2, 18.5, 21.3, 19.8, 17.1],
            "avg_acceptance_rate": [0.78, 0.72, 0.68, 0.58, 0.45],
        })

    fig, ax1 = plt.subplots(figsize=(8, 5))

    color_toks = "#4CAF50"
    color_accept = "#FF9800"

    # tok/s bars
    x = np.arange(len(df))
    bars = ax1.bar(x, df["avg_tok_s"], color=color_toks, alpha=0.8, edgecolor="white",
                   linewidth=0.5, label="Tokens/sec")
    ax1.set_ylabel("Tokens/sec ↑", color=color_toks)
    ax1.set_xlabel("Draft Length (K)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(df["k"])
    ax1.tick_params(axis="y", labelcolor=color_toks)
    ax1.set_ylim(0, df["avg_tok_s"].max() * 1.2)

    # Acceptance rate line on secondary y-axis
    ax2 = ax1.twinx()
    ax2.plot(x, df["avg_acceptance_rate"] * 100, color=color_accept,
             marker="o", linewidth=2, markersize=8, label="Acceptance Rate")
    ax2.set_ylabel("Acceptance Rate (%) ↑", color=color_accept)
    ax2.tick_params(axis="y", labelcolor=color_accept)
    ax2.set_ylim(0, 100)

    # Highlight optimal K
    best_idx = df["avg_tok_s"].idxmax()
    ax1.annotate(f"Best: K={int(df.iloc[best_idx]['k'])}",
                 xy=(best_idx, df.iloc[best_idx]["avg_tok_s"]),
                 xytext=(best_idx, df.iloc[best_idx]["avg_tok_s"] + 1.5),
                 fontsize=10, fontweight="bold", ha="center",
                 arrowprops=dict(arrowstyle="->", color="black"))

    ax1.set_title("PocketLLM — Speculative Decoding K Sweep", fontsize=13, fontweight="bold")
    fig.tight_layout()

    out = output_path or os.path.join(FIGURES_DIR, "k_sweep.png")
    fig.savefig(out)
    if not output_path:
        fig.savefig(os.path.join(BENCHMARKS_DIR, os.path.basename(out)))
    plt.close()
    print(f"[OK] Saved: {out}")


def plot_acceptance_rate_over_time(data_path=None, output_path=None):
    """
    Plot acceptance rate over the course of generation.

    Expected CSV columns: step, proposed, accepted
    """
    apply_style()

    if data_path and os.path.exists(data_path):
        df = pd.read_csv(data_path)
    else:
        # Demo data
        print("[INFO] Using demo data for acceptance rate plot")
        steps = np.arange(1, 41)
        rates = 0.68 + 0.1 * np.sin(steps / 5) + np.random.normal(0, 0.05, len(steps))
        rates = np.clip(rates, 0.3, 1.0)
        df = pd.DataFrame({"step": steps, "acceptance_rate": rates})

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(df["step"], df["acceptance_rate"] * 100, color="#2196F3",
            linewidth=1.5, alpha=0.8)
    ax.fill_between(df["step"], df["acceptance_rate"] * 100, alpha=0.1, color="#2196F3")

    ax.set_xlabel("Decoding Step")
    ax.set_ylabel("Acceptance Rate (%)")
    ax.set_title("PocketLLM — Spec-Dec Acceptance Rate Over Time", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 100)

    # Add target band
    ax.axhspan(60, 75, alpha=0.1, color="green", label="Target range (60–75%)")
    ax.legend()

    plt.tight_layout()
    out = output_path or os.path.join(FIGURES_DIR, "acceptance_rate.png")
    fig.savefig(out)
    if not output_path:
        fig.savefig(os.path.join(BENCHMARKS_DIR, os.path.basename(out)))
    plt.close()
    print(f"[OK] Saved: {out}")


def plot_ppl_comparison(data_path=None, output_path=None):
    """
    Plot perplexity comparison between FP16 and quantized models.
    """
    apply_style()

    if data_path and os.path.exists(data_path):
        df = pd.read_csv(data_path)
    else:
        print("[INFO] Using demo data for PPL comparison")
        df = pd.DataFrame({
            "model": ["Qwen2.5-0.5B FP16", "Qwen2.5-0.5B Q4_K_M",
                       "SmolLM2-135M FP16", "SmolLM2-135M Q4_K_M"],
            "perplexity": [12.45, 12.68, 24.31, 24.89],
        })

    fig, ax = plt.subplots(figsize=(8, 5))

    colors = ["#2196F3", "#FF9800", "#4CAF50", "#F44336"][:len(df)]
    bars = ax.bar(range(len(df)), df["perplexity"], color=colors,
                  edgecolor="white", linewidth=0.5)

    # Add value labels on bars
    for bar, val in zip(bars, df["perplexity"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{val:.2f}", ha="center", fontsize=10, fontweight="bold")

    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df["model"], rotation=25, ha="right")
    ax.set_ylabel("Perplexity (WikiText-2) ↓")
    ax.set_title("PocketLLM — Perplexity Preservation", fontsize=13, fontweight="bold")

    plt.tight_layout()
    out = output_path or os.path.join(FIGURES_DIR, "ppl_comparison.png")
    fig.savefig(out)
    if not output_path:
        fig.savefig(os.path.join(BENCHMARKS_DIR, os.path.basename(out)))
    plt.close()
    print(f"[OK] Saved: {out}")


def generate_all_demo_plots():
    """Generate all plots with demo data for testing."""
    print("╔═══════════════════════════════════════════╗")
    print("║    PocketLLM — Generating All Figures       ║")
    print("╚═══════════════════════════════════════════╝\n")

    os.makedirs(FIGURES_DIR, exist_ok=True)

    plot_ablation_bar()
    plot_timeline()
    plot_k_sweep()
    plot_acceptance_rate_over_time()
    plot_ppl_comparison()

    print(f"\n[OK] All figures saved to: {FIGURES_DIR}/")
    print("     Files:")
    for f in sorted(glob.glob(os.path.join(FIGURES_DIR, "*.png"))):
        print(f"       {os.path.basename(f)}")


# ══════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="PocketLLM — Generate publication-quality plots",
    )
    parser.add_argument("--ablation", type=str, default=None,
                        help="CSV with ablation data")
    parser.add_argument("--timeline", type=str, default=None,
                        help="CSV with time-series data")
    parser.add_argument("--k-sweep", type=str, default=None,
                        help="CSV with K-sweep data")
    parser.add_argument("--all-demo", action="store_true",
                        help="Generate all plots with demo data")

    args = parser.parse_args()

    os.makedirs(FIGURES_DIR, exist_ok=True)

    if args.all_demo:
        generate_all_demo_plots()
    elif args.ablation:
        plot_ablation_bar(args.ablation)
    elif args.timeline:
        plot_timeline(args.timeline)
    elif args.k_sweep:
        plot_k_sweep(args.k_sweep)
    else:
        # Try to find and plot any available data
        csvs = glob.glob(os.path.join(BENCHMARKS_DIR, "*.csv"))
        if csvs:
            print(f"[INFO] Found {len(csvs)} CSV files in benchmarks/")
            for csv_file in csvs:
                name = os.path.basename(csv_file)
                if "k_sweep" in name:
                    plot_k_sweep(csv_file)
                elif "timeline" in name:
                    plot_timeline(csv_file)
                elif "bench" in name:
                    plot_ablation_bar(csv_file)
        else:
            print("[INFO] No benchmark data found. Generating demo plots...")
            generate_all_demo_plots()


if __name__ == "__main__":
    main()
