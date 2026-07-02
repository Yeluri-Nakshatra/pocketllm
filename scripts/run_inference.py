#!/usr/bin/env python3
"""
PocketLLM — Simple Inference Runner
====================================
Validates model loading and runs interactive or batch inference.

Usage:
    python scripts/run_inference.py                          # Interactive chat
    python scripts/run_inference.py --prompt "Hello world"   # Single prompt
    python scripts/run_inference.py --batch prompts.txt      # Batch from file
    python scripts/run_inference.py --model models/custom.gguf  # Custom model path
"""

import argparse
import os
import sys
import time
import yaml

# ──────────────────────────────────────────────
# Resolve project root (one level up from scripts/)
# ──────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


def load_config():
    """Load model configuration from configs/models.yaml."""
    config_path = os.path.join(PROJECT_ROOT, "configs", "models.yaml")
    if not os.path.exists(config_path):
        print(f"[WARN] Config not found at {config_path}, using defaults.")
        return {}
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def resolve_model_path(model_arg, config):
    """Resolve the model path from argument or config."""
    if model_arg:
        path = model_arg if os.path.isabs(model_arg) else os.path.join(PROJECT_ROOT, model_arg)
        if os.path.exists(path):
            return path
        print(f"[ERROR] Model file not found: {path}")
        sys.exit(1)

    # Try config default
    if config and "paths" in config:
        path = os.path.join(PROJECT_ROOT, config["paths"]["target_model_path"])
        if os.path.exists(path):
            return path

    # Search models/ directory
    models_dir = os.path.join(PROJECT_ROOT, "models")
    if os.path.isdir(models_dir):
        gguf_files = [f for f in os.listdir(models_dir) if f.endswith(".gguf")]
        if gguf_files:
            path = os.path.join(models_dir, gguf_files[0])
            print(f"[INFO] Auto-detected model: {gguf_files[0]}")
            return path

    print("[ERROR] No model found. Run: bash models/download_models.sh")
    print("        Or specify: --model path/to/model.gguf")
    sys.exit(1)


def create_llm(model_path, n_ctx=2048, n_gpu_layers=0, verbose=False):
    """Create a llama-cpp-python Llama instance."""
    try:
        from llama_cpp import Llama
    except ImportError:
        print("[ERROR] llama-cpp-python not installed.")
        print("        Run: pip install llama-cpp-python")
        sys.exit(1)

    print(f"[INFO] Loading model: {os.path.basename(model_path)}")
    print(f"[INFO] Context size: {n_ctx}, GPU layers: {n_gpu_layers}")

    llm = Llama(
        model_path=model_path,
        n_ctx=n_ctx,
        n_gpu_layers=n_gpu_layers,
        verbose=verbose,
    )
    print("[OK]   Model loaded successfully.\n")
    return llm


def generate(llm, prompt, max_tokens=200, temperature=0.7, top_p=0.9, stream=True):
    """Generate a response from the model."""
    # Format as chat if the model supports it
    messages = [
        {"role": "user", "content": prompt}
    ]

    t_start = time.perf_counter()

    if stream:
        response_text = ""
        token_count = 0
        first_token_time = None

        output = llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stream=True,
        )

        for chunk in output:
            delta = chunk["choices"][0].get("delta", {})
            content = delta.get("content", "")
            if content:
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                response_text += content
                token_count += 1
                print(content, end="", flush=True)

        print()  # newline after stream
    else:
        output = llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        response_text = output["choices"][0]["message"]["content"]
        token_count = output["usage"]["completion_tokens"]
        first_token_time = t_start
        print(response_text)

    t_end = time.perf_counter()
    elapsed = t_end - t_start
    ttft = (first_token_time - t_start) if first_token_time else 0

    # Print stats
    print(f"\n{'─' * 50}")
    print(f"  Tokens generated : {token_count}")
    print(f"  Total time       : {elapsed:.2f}s")
    print(f"  Tokens/sec       : {token_count / elapsed:.1f}" if elapsed > 0 else "  Tokens/sec       : N/A")
    print(f"  Time-to-first    : {ttft * 1000:.1f}ms")
    print(f"{'─' * 50}\n")

    return response_text


def interactive_mode(llm, max_tokens, temperature, top_p):
    """Run interactive chat loop."""
    print("╔═══════════════════════════════════════════╗")
    print("║    PocketLLM — Interactive Inference       ║")
    print("║    Type 'quit' or Ctrl+C to exit           ║")
    print("╚═══════════════════════════════════════════╝\n")

    while True:
        try:
            prompt = input("You > ").strip()
            if not prompt:
                continue
            if prompt.lower() in ("quit", "exit", "q"):
                print("Goodbye!")
                break

            print("\nModel > ", end="")
            generate(llm, prompt, max_tokens, temperature, top_p, stream=True)

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except EOFError:
            break


def batch_mode(llm, prompts_file, max_tokens, temperature, top_p):
    """Run batch inference from a file of prompts."""
    if not os.path.exists(prompts_file):
        print(f"[ERROR] Prompts file not found: {prompts_file}")
        sys.exit(1)

    with open(prompts_file, "r") as f:
        prompts = [line.strip() for line in f if line.strip()]

    print(f"[INFO] Running batch inference on {len(prompts)} prompts...\n")

    results = []
    for i, prompt in enumerate(prompts, 1):
        print(f"═══ Prompt {i}/{len(prompts)} ═══")
        print(f"  {prompt}\n")
        print("Response > ", end="")
        response = generate(llm, prompt, max_tokens, temperature, top_p, stream=True)
        results.append({"prompt": prompt, "response": response})
        print()

    return results


def main():
    parser = argparse.ArgumentParser(
        description="PocketLLM — Simple Inference Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                                    # Interactive chat
  %(prog)s --prompt "Explain gravity"         # Single prompt
  %(prog)s --batch prompts.txt                # Batch from file
  %(prog)s --model models/custom.gguf         # Custom model
  %(prog)s --n-gpu-layers 35                  # Use GPU offloading
        """,
    )
    parser.add_argument("--model", type=str, default=None,
                        help="Path to GGUF model file")
    parser.add_argument("--prompt", type=str, default=None,
                        help="Single prompt to run")
    parser.add_argument("--batch", type=str, default=None,
                        help="Path to file with one prompt per line")
    parser.add_argument("--max-tokens", type=int, default=200,
                        help="Maximum tokens to generate (default: 200)")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Sampling temperature (default: 0.7)")
    parser.add_argument("--top-p", type=float, default=0.9,
                        help="Top-p sampling (default: 0.9)")
    parser.add_argument("--n-ctx", type=int, default=2048,
                        help="Context window size (default: 2048)")
    parser.add_argument("--n-gpu-layers", type=int, default=0,
                        help="Number of layers to offload to GPU (default: 0)")
    parser.add_argument("--verbose", action="store_true",
                        help="Enable verbose llama.cpp output")

    args = parser.parse_args()

    config = load_config()
    model_path = resolve_model_path(args.model, config)

    llm = create_llm(
        model_path,
        n_ctx=args.n_ctx,
        n_gpu_layers=args.n_gpu_layers,
        verbose=args.verbose,
    )

    if args.prompt:
        print(f"\nPrompt: {args.prompt}\n")
        print("Response > ", end="")
        generate(llm, args.prompt, args.max_tokens, args.temperature, args.top_p, stream=True)
    elif args.batch:
        batch_mode(llm, args.batch, args.max_tokens, args.temperature, args.top_p)
    else:
        interactive_mode(llm, args.max_tokens, args.temperature, args.top_p)


if __name__ == "__main__":
    main()
