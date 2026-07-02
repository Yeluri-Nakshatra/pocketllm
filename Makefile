# ╔═══════════════════════════════════════════════════╗
# ║            PocketLLM — Makefile                    ║
# ║  Reproducible workflow for on-device LLM research  ║
# ╚═══════════════════════════════════════════════════╝

SHELL := /bin/bash
PYTHON := python3
PIP := pip3
PROJECT_ROOT := $(shell pwd)

# ─── Default target ───
.PHONY: help
help:
	@echo ""
	@echo "╔═══════════════════════════════════════════════════╗"
	@echo "║            PocketLLM — Makefile                    ║"
	@echo "╚═══════════════════════════════════════════════════╝"
	@echo ""
	@echo "  Setup:"
	@echo "    make setup           Install Python dependencies"
	@echo "    make download-models Download GGUF models (~450MB)"
	@echo "    make download-all    Download all models incl FP16 (~2GB)"
	@echo ""
	@echo "  Run:"
	@echo "    make inference       Interactive chat with target model"
	@echo "    make baseline        Run FP16 baseline benchmark"
	@echo "    make bench           Run Q4 benchmark (3 runs)"
	@echo "    make spec-decode     Run speculative decoding"
	@echo "    make k-sweep         Sweep K values {3,4,5,7,10}"
	@echo "    make eval-ppl        Evaluate perplexity on WikiText-2"
	@echo "    make ppl-compare     Compare FP16 vs Q4 perplexity"
	@echo ""
	@echo "  Figures:"
	@echo "    make figures         Generate all plots from benchmark CSVs"
	@echo "    make demo-figures    Generate demo plots (no real data needed)"
	@echo ""
	@echo "  Utilities:"
	@echo "    make check           Verify project structure and dependencies"
	@echo "    make clean           Remove generated files"
	@echo "    make clean-all       Remove everything (including models)"
	@echo ""

# ─── Phase 0: Setup ───
.PHONY: setup
setup:
	@echo "━━━ Installing Python dependencies ━━━"
	$(PIP) install -r requirements.txt
	@echo ""
	@echo "[OK] Setup complete. Next: make download-models"

.PHONY: download-models
download-models:
	@echo "━━━ Downloading Q4_K_M models ━━━"
	bash models/download_models.sh --q4

.PHONY: download-all
download-all:
	@echo "━━━ Downloading all models (Q4 + FP16) ━━━"
	bash models/download_models.sh --all

# ─── Phase 1: Baseline ───
.PHONY: baseline
baseline:
	@echo "━━━ Running FP16 Baseline Benchmark ━━━"
	$(PYTHON) scripts/benchmark.py \
		--model models/qwen2.5-0.5b-instruct-fp16.gguf \
		--config-name FP16-CPU \
		--runs 3 \
		--tokens 200 \
		--cooldown 10

.PHONY: inference
inference:
	@echo "━━━ Interactive Inference ━━━"
	$(PYTHON) scripts/run_inference.py

# ─── Phase 2: Quantized Benchmark ───
.PHONY: bench
bench:
	@echo "━━━ Running Q4_K_M Benchmark ━━━"
	$(PYTHON) scripts/benchmark.py \
		--config-name Q4-CPU \
		--runs 3 \
		--tokens 200 \
		--cooldown 10

# ─── Phase 4: Speculative Decoding ───
.PHONY: spec-decode
spec-decode:
	@echo "━━━ Running Speculative Decoding ━━━"
	$(PYTHON) scripts/speculative_decode.py --k 5

.PHONY: k-sweep
k-sweep:
	@echo "━━━ Running K-value Sweep ━━━"
	$(PYTHON) scripts/speculative_decode.py --sweep

# ─── Phase 5: Perplexity Evaluation ───
.PHONY: eval-ppl
eval-ppl:
	@echo "━━━ Evaluating Perplexity ━━━"
	$(PYTHON) scripts/evaluate_ppl.py

.PHONY: ppl-compare
ppl-compare:
	@echo "━━━ Comparing FP16 vs Q4 Perplexity ━━━"
	$(PYTHON) scripts/evaluate_ppl.py --compare

# ─── Figures ───
.PHONY: figures
figures:
	@echo "━━━ Generating Figures ━━━"
	$(PYTHON) figures/plot_results.py

.PHONY: demo-figures
demo-figures:
	@echo "━━━ Generating Demo Figures ━━━"
	$(PYTHON) figures/plot_results.py --all-demo

# ─── Utilities ───
.PHONY: check
check:
	@echo "━━━ Checking Project Structure ━━━"
	@echo ""
	@echo "Directories:"
	@for d in models scripts benchmarks figures configs android report; do \
		if [ -d $$d ]; then echo "  ✓ $$d/"; else echo "  ✗ $$d/ MISSING"; fi; \
	done
	@echo ""
	@echo "Config files:"
	@for f in configs/models.yaml configs/benchmark.yaml; do \
		if [ -f $$f ]; then echo "  ✓ $$f"; else echo "  ✗ $$f MISSING"; fi; \
	done
	@echo ""
	@echo "Scripts:"
	@for f in scripts/run_inference.py scripts/benchmark.py scripts/speculative_decode.py scripts/evaluate_ppl.py figures/plot_results.py; do \
		if [ -f $$f ]; then echo "  ✓ $$f"; else echo "  ✗ $$f MISSING"; fi; \
	done
	@echo ""
	@echo "Models:"
	@ls -lh models/*.gguf 2>/dev/null || echo "  (no models downloaded yet)"
	@echo ""
	@echo "Python dependencies:"
	@$(PYTHON) -c "import llama_cpp; print('  ✓ llama-cpp-python')" 2>/dev/null || echo "  ✗ llama-cpp-python (run: make setup)"
	@$(PYTHON) -c "import yaml; print('  ✓ pyyaml')" 2>/dev/null || echo "  ✗ pyyaml"
	@$(PYTHON) -c "import matplotlib; print('  ✓ matplotlib')" 2>/dev/null || echo "  ✗ matplotlib"
	@$(PYTHON) -c "import psutil; print('  ✓ psutil')" 2>/dev/null || echo "  ✗ psutil"
	@echo ""

.PHONY: clean
clean:
	@echo "━━━ Cleaning generated files ━━━"
	rm -f benchmarks/*.csv benchmarks/*.json
	rm -f figures/*.png figures/*.pdf figures/*.svg
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	@echo "[OK] Cleaned."

.PHONY: clean-all
clean-all: clean
	@echo "━━━ Removing models ━━━"
	rm -f models/*.gguf models/*.bin
	@echo "[OK] All cleaned."
