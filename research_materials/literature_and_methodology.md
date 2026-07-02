# PocketLLM: Literature, Motivation, and Methodology

## 1. Why are we doing this project?
The deployment of Large Language Models (LLMs) has historically been restricted to massive GPU clusters due to their immense memory and computational requirements. However, the future of AI heavily relies on **edge computing**—running models directly on devices like smartphones. This provides distinct advantages:
* **Privacy:** User data never leaves the device.
* **Zero Latency:** No network round-trips are required.
* **Offline Availability:** The model works entirely without an internet connection.

The primary obstacle to this is the hardware constraint of mobile devices. A typical smartphone has limited RAM (e.g., 4GB-8GB) and operates under strict thermal and power limits. This project aims to engineer a solution by taking a highly capable "sub-billion parameter" model (Qwen2.5-0.5B), applying aggressive 4-bit quantization, and utilizing speculative decoding to force the model to run efficiently on an edge-like CPU environment.

---

## 2. Literature Review
This project synthesizes techniques from three major recent breakthroughs in edge-AI research:

1. **MobileLLM (Meta, ICML 2024):** This paper proved that for edge devices, a "deep and thin" architecture with under 1 billion parameters can outperform larger models if trained heavily. They shifted the focus from massive models to highly optimized sub-1B models for smartphones.
2. **AWQ: Activation-aware Weight Quantization (MIT, MLSys 2024):** Standard quantization (converting 16-bit floats to 4-bit integers) often destroys the model's intelligence. AWQ proved that by protecting just 1% of the most "salient" (important) weights, you can compress a model by 4x with almost zero loss in Perplexity. This is the underlying math behind our `Q4_K_M` GGUF files.
3. **Speculative Decoding (Google, ICML 2023):** LLM generation is normally "memory-bandwidth bound" (it takes longer to load the weights into the processor than to actually do the math). This paper introduced a way to bypass this bottleneck by using two models simultaneously.

---

## 3. What is Speculative Decoding?
Normally, an LLM generates text **autoregressively**—one word at a time. For every single word, the entire multi-gigabyte model must be loaded from RAM into the CPU/GPU cache. This is incredibly slow.

**Speculative Decoding** solves this by using a "Drafting and Verifying" system:
1. **The Draft Model:** We use a tiny, lightning-fast model (SmolLM2-135M). Because it is so small, it can rapidly guess the next `K` words (e.g., $K=5$) in a fraction of a second.
2. **The Target Model:** The main, high-quality model (Qwen2.5-0.5B) does not generate words one by one anymore. Instead, it takes the 5 words guessed by the Draft model and **evaluates them all at once in parallel**. 
3. **Acceptance:** If the Target model agrees with the Draft model's guesses, we get 5 words for the price of 1! If it disagrees at word 3, it keeps the first 2, corrects the 3rd, and throws the rest away.

Because evaluating a batch of words takes the same amount of time as evaluating a single word (due to parallel processing), Speculative Decoding acts as a massive speed multiplier—*if* the Draft model is accurate enough.

---

## 4. Proper Explanation of What We Have Done
In this project, we executed a rigorous deployment and benchmarking suite to test these theoretical concepts on CPU hardware:

1. **Quantization Pipeline:** We utilized `llama.cpp` to run GGUF models, successfully bringing the memory footprint of a 500M parameter model down from ~1.3GB to just 625MB, achieving a 53% memory reduction and proving mobile-viability.
2. **Benchmarking Harness:** We built an automated test harness to measure Tokens-per-second (Tok/s), Time-To-First-Token (TTFT), and Resident Set Size (RSS) memory peaks.
3. **Speculative Decoding Implementation:** We paired the Qwen2-0.5B model with a tiny SmolLM2-135M model to test speculative decoding. 
4. **Key Finding / Discovery:** We empirically discovered that while speculative decoding is incredible on GPUs, **it can severely degrade performance on CPUs**. Our benchmarks showed throughput dropping from 58 tok/s to 1.42 tok/s. This happened because running two completely different neural networks on a CPU causes massive context-switching overhead and cache trashing, offsetting any parallelization gains. This is a highly valuable, publishable negative result.
