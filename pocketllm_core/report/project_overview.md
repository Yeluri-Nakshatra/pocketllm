# PocketLLM Project Overview

## What is this project?
PocketLLM is a research project designed to deploy a **sub-billion-parameter Large Language Model (LLM)** on edge devices (like real Android hardware) efficiently. It focuses on applying optimizations like **4-bit quantization** and **speculative decoding** to maximize generation speed and minimize memory usage, all while producing a rigorous research report with measurable metrics (like Tokens per second, Time-to-First-Token, and Peak RAM).

## What Models are we using?
We are using highly capable but extremely compact models that have been quantized to 4-bit (`Q4_K_M` via `llama.cpp` GGUF formats) to fit into mobile-friendly memory footprints:

1. **Target Model:** [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) 
   - **Parameters:** 500 Million
   - **Role:** The main, high-quality model that generates the final responses.
   - **Format:** GGUF Q4_K_M (~350MB memory footprint)

2. **Draft Model:** [SmolLM2-135M-Instruct](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF)
   - **Parameters:** 135 Million
   - **Role:** A tiny, lightning-fast model used purely for **Speculative Decoding**. It guesses the next `K` tokens quickly, and the Target Model simply verifies them in parallel, massively speeding up overall generation.
   - **Format:** GGUF Q4_K_M (~100MB memory footprint)

## Detailed Flow of What's Happening
Here is the step-by-step workflow of what the project actually does under the hood:

1. **Setup & Quantization:** The project relies on `llama-cpp-python` to interact with GGUF models. It downloads the pre-quantized Q4 models to avoid the overhead of quantizing them locally.
2. **Interactive Inference (`make inference`):** A direct chat loop interacting with the Target Model. It loads the `Qwen2.5-0.5B` model into memory and streams tokens back to the user.
3. **Benchmarking (`make bench`):** This is the rigorous scientific part of the project. It loads the model, disables GPU layers (to simulate raw CPU usage on a phone), feeds it standard prompts, and logs vital hardware metrics (Tokens/sec, Time-To-First-Token, and RAM usage via `/proc/self/status`). It then outputs these into a `.csv` file.
4. **Speculative Decoding (`make spec-decode`):** It runs an inference test using *both* models simultaneously to benchmark how much faster generation becomes when the Draft Model predicts tokens and the Target Model verifies them.
5. **Evaluation & Visualization (`make eval-ppl` & `make figures`):** Finally, it measures the Perplexity (quality degradation from quantization) on the WikiText-2 dataset and plots the results into publication-ready graphs.

---

## Guide: WSL lo ela run cheyyalo ani... (Windows Subsystem for Linux)


### Step 1: Install System Prerequisites
Open WSL terminal and run:
```bash
sudo apt update
sudo apt install -y python3 python3-pip python3-venv make build-essential
```

### Step 2: Clone the Project
```bash
git clone <your_repo_url_here> pocketllm_core
cd pocketllm_core
```
*(Make sure you pulls the latest version andi where we updated the `download_models.sh` script to use `hf download`!)*

### Step 3: Set up a Virtual Environment
Recent Ubuntu versions block system-wide pip installs (`externally-managed-environment`). Using a virtual environment is the cleanest way to fix this on WSL andi...
```bash
# Create a virtual environment named 'venv'
python3 -m venv venv

# Activate the virtual environment (she must do this every time she opens a new terminal)
source venv/bin/activate
```

### Step 4: Install Dependencies & Download Models
While the virtual environment is activated, run the Makefile commands andi..:
```bash
# Install required python packages
make setup

# Download the Q4 models
make download-models
```

### Step 5: Run the Project!
Once the models finish downloading, you can run the benchmark or the interactive chat:
```bash
# Test that it works and see the speed metrics
make bench

# Start the interactive terminal chat
make inference
```
