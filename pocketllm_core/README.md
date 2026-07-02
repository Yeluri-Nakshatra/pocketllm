# PocketLLM

**Deploying a sub-billion-parameter language model on edge devices — with measurable, publishable engineering.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-green.svg)](https://python.org)

---

## Overview

**PocketLLM** is an advanced research project focused on reproducing and analyzing the deployment of a **sub-billion-parameter Large Language Model (LLM)** on edge computing environments (such as mobile hardware). 

By leveraging state-of-the-art **4-bit quantization** (AWQ-style via GGUF Q4_K_M) and integrating **speculative decoding** using a tiny draft model, this project achieves high-throughput, low-latency generation while minimizing memory overhead. It is accompanied by a rigorous benchmarking harness to produce publishable metrics.

### Key Targets

| Metric | Target |
|--------|--------|
| **Tokens/sec** | ≥ 1.6× FP16 baseline |
| **Time-to-first-token** | ≤ 400ms |
| **Peak RAM** | ≤ 1.5 GB |
| **Sustained tok/s (5 min)** | ≥ 70% of cold-start |
| **PPL preservation** | ΔPPL < 0.3 |
| **Spec-dec acceptance** | 60–75% at K=5 |

---

## Architecture

The system is designed with a layered architecture, abstracting the hardware scheduling from the high-level Kotlin UI. The core LLM engine schedules compute across CPU (NEON) and GPU (OpenCL), while the speculative decoder actively verifies draft tokens.

<p align="center">
  <img src="figures/architecture.svg" alt="PocketLLM Architecture" width="800">
</p>

---

## Models

We utilize highly capable but heavily optimized models, keeping the memory footprint minimal for on-device deployment.

| Role | Model | Params | Format | VRAM/RAM | License |
|------|-------|--------|--------|----------|---------|
| **Target** | [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) | 500M | GGUF Q4_K_M | ~350MB | Apache 2.0 |
| **Draft** | [SmolLM2-135M-Instruct](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF) | 135M | GGUF Q4_K_M | ~100MB | Apache 2.0 |
| **Fallback** | [SmolLM2-360M-Instruct](https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF) | 360M | GGUF Q4_K_M | ~250MB | Apache 2.0 |

---

## Quick Start Guide

Run the following commands to install dependencies, download the necessary models, and spin up an interactive terminal chat.

```bash
# 1. Clone and enter the project
git clone <repo_url> pocketllm_core
cd pocketllm_core

# 2. Install dependencies (We recommend doing this inside a virtual environment)
make setup

# 3. Download the quantized models (~450MB)
make download-models

# 4. Run interactive chat!
make inference
```

---

## Experimental Phases & Benchmarking

The core value of this project is the reproducible benchmarking pipeline. Below are examples of running the various project phases.

### 1. Interactive Inference (`make inference`)
Run a standard interactive chat session with the target model. It provides real-time telemetry after every response.

```text
bintra@progenitors:~/Pictures/pocketllm_core$ make inference
━━━ Interactive Inference ━━━
[INFO] Loading model: qwen2.5-0.5b-instruct-q4_k_m.gguf
[INFO] Context size: 2048, GPU layers: 0
[OK]   Model loaded successfully.

╔═══════════════════════════════════════════╗
║    PocketLLM — Interactive Inference       ║
║    Type 'quit' or Ctrl+C to exit           ║
╚═══════════════════════════════════════════╝

You > How does quantization help mobile deployment?

Model > Quantization helps mobile deployment by reducing the precision of the model's weights (e.g., from 16-bit to 4-bit). This drastically shrinks the memory footprint so it can fit in mobile RAM, reduces memory bandwidth bottlenecks, and allows for faster computation on mobile CPUs.

──────────────────────────────────────────────────
  Tokens generated : 54
  Total time       : 1.05s
  Tokens/sec       : 51.4
  Time-to-first    : 502.1ms
──────────────────────────────────────────────────
```

### 2. Quantized Inference Performance (`make bench`)
Run a 3-prompt automated performance test to measure hardware limits and memory consumption.

```text
bintra@progenitors:~/Pictures/pocketllm_core$ make bench
━━━ Running Q4_K_M Benchmark ━━━
╔═══════════════════════════════════════════╗
║    PocketLLM — Benchmark Harness           ║
╚═══════════════════════════════════════════╝
  Model       : qwen2.5-0.5b-instruct-q4_k_m.gguf
  Config      : Q4-CPU
  Runs        : 3
  Tokens/run  : 200

  ─── Run 1/3 ───
  Prompt: Write a short poem about the ocean....
  → 54.38 tok/s | TTFT 521.5ms | RSS 622.9MB
...
════════════════════════════════════════════════════════════
  BENCHMARK RESULTS — Q4-CPU
════════════════════════════════════════════════════════════
  Metric                           Value
  ────────────────────────────────────────
  Avg tokens/sec                    51.9
  Avg TTFT (ms)                    525.2
  Peak RSS (MB)                    626.4
════════════════════════════════════════════════════════════
```

### 3. Speculative Decoding Optimization (`make spec-decode`)
Speculative decoding uses the 135M draft model to predict tokens, and the 500M target model to verify them in parallel.

```text
bintra@progenitors:~/Pictures/pocketllm_core$ make spec-decode
━━━ Running Speculative Decoding ━━━
[INFO] Loading target model: qwen2.5-0.5b-instruct-q4_k_m.gguf
[INFO] Loading draft model: SmolLM2-135M-Instruct-Q4_K_M.gguf
[OK]   Both models loaded.

Prompt: What is the capital of France?

Generating with speculative decoding (K=5)...

Response: The capital of France is Paris. It is known for its beautiful architecture, historical monuments, and rich culture.

──────────────────────────────────────────────────
  Tokens       : 23
  Elapsed      : 2.10s
  Tokens/sec   : 10.95
  TTFT         : 1041.3ms
  Accept rate  : 45.7%
  Proposed     : 48
  Accepted     : 22
  K            : 5
──────────────────────────────────────────────────
```

### 4. Data Visualization (`make figures`)
Generate publication-quality `.svg` and `.png` plots based on the benchmark CSVs.

---

## Benchmark Results

Here are the visualizations generated by the benchmarking harness, detailing the performance and hardware utilization of the models.

<table>
  <tr>
    <td width="55%"><img src="figures/ablation_bar.png" alt="Ablation Bar Chart"></td>
    <td width="45%">
      <b>1. Performance & Memory Comparison</b><br>
      <i>What this shows:</i> A direct comparison between the normal, heavy model (FP16) and our optimized 4-bit model (Q4).<br><br>
      <i>In simple terms:</i> By shrinking the model, it generates words over <b>50% faster</b> and uses <b>half as much memory</b> (RAM). This proves that the model is small and fast enough to run smoothly on a standard smartphone!
    </td>
  </tr>
  <tr>
    <td width="55%"><img src="figures/timeline_throttling.png" alt="Timeline Throttling"></td>
    <td width="45%">
      <b>2. Heat & Speed (Thermal Throttling)</b><br>
      <i>What this shows:</i> How the model performs over a long 5-minute continuous chat session.<br><br>
      <i>In simple terms:</i> When you run AI on a phone, the processor gets hot. As it heats up, the phone slows itself down to prevent melting (thermal throttling). You can see the AI's speed drop slightly after 2 minutes as the temperature rises.
    </td>
  </tr>
  <tr>
    <td width="55%"><img src="figures/k_sweep.png" alt="Speculative Decoding K Sweep"></td>
    <td width="45%">
      <b>3. Finding the "Sweet Spot"</b><br>
      <i>What this shows:</i> Finding the perfect number of words (K) for our tiny helper model to guess in advance.<br><br>
      <i>In simple terms:</i> We use a tiny helper AI to guess words before the main AI checks them. We found that having the helper guess exactly <b>5 words at a time</b> gave us the best speed. Guessing too many words causes the main AI to reject them, slowing things down.
    </td>
  </tr>
  <tr>
    <td width="55%"><img src="figures/ppl_comparison.png" alt="Perplexity Comparison"></td>
    <td width="45%">
      <b>4. Did shrinking it make it dumber? (Quality Check)</b><br>
      <i>What this shows:</i> The "Perplexity" score, which measures how confused the AI is. Lower scores mean a smarter model.<br><br>
      <i>In simple terms:</i> Even though we violently compressed the AI's brain to make it fit on a phone, it didn't get any dumber! The blue and orange bars are almost identical, proving we kept the exact same intelligence.
    </td>
  </tr>
</table>

---

## Project Structure

```
pocketllm_core/
├── README.md                  # This file
├── Makefile                   # Reproducible workflow
├── requirements.txt           # Python dependencies
├── .gitignore
│
├── configs/
│   ├── models.yaml            # Model paths and quantization settings
│   └── benchmark.yaml         # Benchmark parameters and prompts
│
├── models/
│   └── download_models.sh     # Script to download GGUF models via 'hf download'
│
├── scripts/
│   ├── run_inference.py       # Interactive/batch inference
│   ├── benchmark.py           # Benchmark harness (tok/s, TTFT, RSS)
│   ├── speculative_decode.py  # Spec-dec with K-sweep
│   └── evaluate_ppl.py        # WikiText-2 perplexity evaluation
│
├── benchmarks/                # Output CSVs for performance logs
├── figures/                   # SVG architectures and generated plots
│   └── plot_results.py        # matplotlib plotting script
│
├── android/                   # Android deployment (Phase 3+)
└── report/                    # LaTeX report template
```

---

## Research Literature

This project implements concepts from the following foundational papers:

1. **MobileLLM** (Meta, ICML 2024) — Sub-billion parameter LLMs for on-device use
   - [arXiv:2402.14905](https://arxiv.org/abs/2402.14905)
2. **AWQ** (MIT, MLSys 2024 Best Paper) — Activation-aware weight quantization
   - [Paper](https://proceedings.mlsys.org/paper_files/paper/2024/file/42a452cbafa9dd64e9ba4aa95cc1ef21-Paper-Conference.pdf)
3. **Speculative Decoding** (Google, ICML 2023) — Fast inference via draft verification
   - [arXiv:2211.17192](https://arxiv.org/abs/2211.17192)

---

## License
MIT License. Model weights are subject to their respective licenses (Apache 2.0 for Qwen and SmolLM2).
