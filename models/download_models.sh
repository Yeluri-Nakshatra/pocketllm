#!/usr/bin/env bash
# ============================================
# PocketLLM — Model Download Script
# ============================================
# Downloads pre-quantized GGUF models from HuggingFace.
# Usage: bash models/download_models.sh [--all | --target | --draft | --fp16]
#
# Models:
#   Target:  Qwen2.5-0.5B-Instruct (Q4_K_M) — ~350MB
#   Draft:   SmolLM2-135M-Instruct (Q4_K_M)  — ~100MB
#   FP16:    Both models in FP16 for baseline  — ~1.5GB total

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="$SCRIPT_DIR"

# Color output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

log_info()  { echo -e "${BLUE}[INFO]${NC}  $1"; }
log_ok()    { echo -e "${GREEN}[OK]${NC}    $1"; }
log_warn()  { echo -e "${YELLOW}[WARN]${NC}  $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }

# Check if hf is available
check_hf_cli() {
    if ! command -v hf &> /dev/null; then
        log_error "hf not found. Install with: pip install huggingface-hub"
        exit 1
    fi
}

# Download a specific file from a HuggingFace repo
download_model() {
    local repo="$1"
    local filename="$2"
    local dest_dir="$3"
    local dest_path="$dest_dir/$filename"

    if [ -f "$dest_path" ]; then
        log_ok "Already exists: $filename"
        return 0
    fi

    log_info "Downloading $filename from $repo..."
    hf download "$repo" \
        --include "$filename" \
        --local-dir "$dest_dir"

    if [ -f "$dest_path" ]; then
        local size=$(du -sh "$dest_path" | cut -f1)
        log_ok "Downloaded: $filename ($size)"
    else
        log_error "Failed to download: $filename"
        return 1
    fi
}

# ─── Target model: Qwen2.5-0.5B-Instruct ───
download_target_q4() {
    log_info "━━━ Target Model (Q4_K_M) ━━━"
    download_model \
        "Qwen/Qwen2.5-0.5B-Instruct-GGUF" \
        "qwen2.5-0.5b-instruct-q4_k_m.gguf" \
        "$MODELS_DIR"
}

download_target_fp16() {
    log_info "━━━ Target Model (FP16 Baseline) ━━━"
    download_model \
        "Qwen/Qwen2.5-0.5B-Instruct-GGUF" \
        "qwen2.5-0.5b-instruct-fp16.gguf" \
        "$MODELS_DIR"
}

# ─── Draft model: SmolLM2-135M-Instruct ───
download_draft_q4() {
    log_info "━━━ Draft Model (Q4_K_M) ━━━"
    download_model \
        "bartowski/SmolLM2-135M-Instruct-GGUF" \
        "SmolLM2-135M-Instruct-Q4_K_M.gguf" \
        "$MODELS_DIR"
}

download_draft_fp16() {
    log_info "━━━ Draft Model (FP16 Baseline) ━━━"
    download_model \
        "bartowski/SmolLM2-135M-Instruct-GGUF" \
        "SmolLM2-135M-Instruct-f16.gguf" \
        "$MODELS_DIR"
}

# ─── Print usage ───
usage() {
    echo ""
    echo "Usage: $0 [--all | --target | --draft | --fp16 | --q4]"
    echo ""
    echo "Options:"
    echo "  --all      Download everything (Q4 + FP16 for both models)"
    echo "  --target   Download target model Q4_K_M only (~350MB)"
    echo "  --draft    Download draft model Q4_K_M only (~100MB)"
    echo "  --q4       Download both models Q4_K_M only (~450MB)"
    echo "  --fp16     Download both models FP16 only (~1.5GB)"
    echo ""
    echo "Default (no args): downloads Q4_K_M for both models (~450MB)"
    echo ""
}

# ─── Main ───
main() {
    check_hf_cli

    echo ""
    echo "╔═══════════════════════════════════════════╗"
    echo "║    PocketLLM — Model Download Script      ║"
    echo "╚═══════════════════════════════════════════╝"
    echo ""

    local mode="${1:---q4}"

    case "$mode" in
        --all)
            download_target_q4
            download_target_fp16
            download_draft_q4
            download_draft_fp16
            ;;
        --target)
            download_target_q4
            ;;
        --draft)
            download_draft_q4
            ;;
        --q4)
            download_target_q4
            download_draft_q4
            ;;
        --fp16)
            download_target_fp16
            download_draft_fp16
            ;;
        --help|-h)
            usage
            exit 0
            ;;
        *)
            log_error "Unknown option: $mode"
            usage
            exit 1
            ;;
    esac

    echo ""
    log_ok "Done! Models saved to: $MODELS_DIR"
    echo ""
    ls -lh "$MODELS_DIR"/*.gguf 2>/dev/null || log_warn "No .gguf files found."
}

main "$@"
