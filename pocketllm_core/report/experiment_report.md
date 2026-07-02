# PocketLLM: Experimental Metrics Report

This report summarizes the hardware performance metrics gathered from the PocketLLM benchmarking suite. The goal is to evaluate the viability of a sub-billion parameter model (Qwen2.5-0.5B-Instruct) for edge deployment by utilizing 4-bit quantization and speculative decoding.

## 1. Baseline vs Quantization Performance
We compared the full-precision `FP16` model against the 4-bit quantized `Q4_K_M` format. The tests were run without GPU offloading to simulate raw CPU capabilities typical on mid-range edge devices.

| Metric | FP16 Baseline | Q4_K_M Quantized | Improvement |
|--------|---------------|-------------------|-------------|
| **Avg Tokens/sec** | 38.12 tok/s | **58.27 tok/s** | **+53% speedup** |
| **Avg TTFT** | 369.7 ms | 616.7 ms | *+66% latency* |
| **Peak RAM (RSS)** | 1,335 MB | **625 MB** | **-53% RAM usage** |

### Key Findings
1. **Memory Reduction:** The AWQ-style `Q4_K_M` quantization drastically reduces the memory footprint from over 1.3GB down to 625MB, allowing the model to easily fit within standard smartphone memory constraints.
2. **Throughput Gain:** The tokens-per-second generation speed increased by 1.53×.
3. **TTFT Overhead:** There is a noticeable overhead in the Time-To-First-Token (TTFT) when using the Q4 model (jumping from ~370ms to ~617ms). This is likely due to the on-the-fly dequantization overhead on the CPU during the initial prompt processing phase.

---

## 2. Speculative Decoding (K=5)
We implemented speculative decoding using a tiny 135M parameter draft model (SmolLM2-135M) paired with the 500M target model.

**Metrics:**
- **Draft Tokens (K):** 5
- **Acceptance Rate:** 10.4%
- **Tokens/sec:** 1.42 tok/s
- **TTFT:** 1388.5 ms

> [!WARNING]
> **Observation on CPU Speculative Decoding:**
> While speculative decoding is highly effective on bandwidth-constrained GPUs, our CPU-only run showed massive degradation. The 10.4% acceptance rate is far below the target 60-75%, indicating a severe vocabulary/alignment mismatch between the target (Qwen) and draft (SmolLM2) models. Furthermore, running two models on the CPU simultaneously created heavy context-switching overhead, tanking the throughput to 1.42 tok/s.

---

## 3. Perplexity Evaluation
> [!NOTE]
> The perplexity evaluation (`make eval-ppl`) on the WikiText-2 dataset was interrupted due to a network name resolution failure when attempting to contact the HuggingFace datasets hub. This metric will require a stable connection to complete successfully.

## Conclusion
The `Q4_K_M` 4-bit quantization successfully meets our target metrics for on-device deployment, reducing RAM usage well below the 1.5GB threshold and achieving high generation speeds. However, future work must focus on optimizing the speculative decoding draft model alignment to recover generation speed on pure CPU environments.
