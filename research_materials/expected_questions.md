# PocketLLM: Expected Questions & Detailed Answers

When presenting or defending this project, you can expect the following technical questions regarding the architecture, design choices, and experimental results.

### Q1: What is the main bottleneck for running Large Language Models on mobile devices?
**Answer:** The primary bottleneck is **Memory Bandwidth**, not raw compute (FLOPs). LLMs are memory-bound during generation. For every single token (word) generated, the processor must read the entire multi-gigabyte weight matrix from the RAM into the CPU/GPU registers. Mobile devices have much slower memory bandwidth than desktop GPUs, meaning the processor spends most of its time sitting idle waiting for data to arrive from RAM. This is why we use quantization (to shrink the data size) and speculative decoding (to evaluate multiple tokens per memory load).

### Q2: Why did you choose 4-bit Quantization (`Q4_K_M`)? Doesn't that destroy the model's intelligence?
**Answer:** Standard naive quantization does degrade intelligence, but we utilize Activation-aware Weight Quantization (AWQ) formatted via GGUF. Research shows that only about 1% of a model's weights are "salient" (highly important for accuracy). By preserving those specific weights in higher precision and compressing the rest to 4-bit, we achieve a massive 4x reduction in memory (fitting a 500M model into ~350MB of RAM) while keeping the Perplexity (PPL) degradation to a negligible minimum ($\Delta$PPL < 0.3).

### Q3: How exactly does Speculative Decoding provide a speedup?
**Answer:** It transforms the memory-bound token generation process into a parallel batch-processing task. A tiny, fast "Draft" model guesses $K$ tokens. The larger "Target" model then evaluates all $K$ tokens simultaneously in a single forward pass. Because evaluating a batch of $K$ tokens takes roughly the same amount of time as evaluating $1$ token (due to parallelization and single memory loads), any tokens accepted by the Target model essentially represent "free" speedups. 

### Q4: In your results, Speculative Decoding actually performed *worse* on the CPU, dropping to 1.42 tok/s. Why did this happen?
**Answer:** This is one of the most important findings of the project! Speculative Decoding is designed for GPUs with massive VRAM bandwidth. On a standard CPU, loading two entirely different model architectures (Qwen and SmolLM2) into the limited CPU cache causes catastrophic **cache trashing** and **context-switching overhead**. The CPU has to constantly flush and swap the weights of the two models, completely eliminating the parallelization benefits. To fix this in the future, the Draft model must share the exact same architectural blocks and vocabulary as the Target model (e.g., using a pruned version of Qwen instead of SmolLM2).

### Q5: Why is there a spike in Time-To-First-Token (TTFT) when using the Q4 model compared to the FP16 model?
**Answer:** When the user sends a prompt, the model has to process the entire prompt sequence at once to build the initial KV-cache (this is the "pre-fill" stage). While generating tokens one-by-one is memory-bound, the pre-fill stage is highly **compute-bound**. The Q4 model requires on-the-fly dequantization (converting 4-bit integers back to 16-bit floats for calculation) using the CPU. This extra integer-math overhead slows down the pre-fill stage, causing the TTFT to increase from ~370ms to ~617ms.

### Q6: How does this project expand upon existing edge-AI research?
**Answer:** Most edge-AI research happens in simulations or highly controlled server environments mimicking mobile specs. PocketLLM provides a reproducible, bare-metal engineering harness that empirically proves how theoretical algorithms (like Speculative Decoding) behave under strict, hardware-level CPU constraints. It bridges the gap between theoretical math (AWQ) and practical mobile software engineering (Android JNI / CPU scheduling).
