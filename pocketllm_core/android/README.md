# PocketLLM — Android Deployment

> **Status**: Phase 3+ (requires physical Android device)

This directory will contain the Android project for on-device LLM deployment.

## Prerequisites

- Android Studio (latest stable)
- NDK 27.0.11718014
- JDK 17+
- Physical Android phone (8GB+ RAM, Android 12+)
- USB cable with debugging enabled

## Deployment Options

### Option 1: MLC-LLM (Recommended for research)

MLC-LLM provides a TVM-based runtime with OpenCL support for Adreno/Mali GPUs.

```bash
# Clone MLC-LLM
git clone --recursive https://github.com/mlc-ai/mlc-llm.git

# Convert model to MLC format
mlc_llm convert_weight models/Qwen2.5-0.5B-Instruct --quantization q4f16_1 \
    -o dist/qwen-0.5b-q4

# Compile for Android
mlc_llm compile dist/qwen-0.5b-q4/mlc-chat-config.json \
    --device android --opt O2 -o dist/qwen-0.5b-q4/lib.tar

# Build APK
cd mlc-llm/android/MLCChat
mlc_llm package
# Open in Android Studio → Run
```

### Option 2: llama.cpp Android (Simpler)

llama.cpp can be cross-compiled for Android using the NDK.

```bash
# Cross-compile for Android ARM64
cmake -B build-android \
    -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake \
    -DANDROID_ABI=arm64-v8a \
    -DANDROID_PLATFORM=android-24

cmake --build build-android --config Release
```

## Benchmark Harness (Kotlin)

See the playbook for instrumentation code covering:
- Tokens/sec via rolling window
- Peak RSS via `/proc/self/status`
- Energy via `BatteryManager` API
- SoC temperature via `/sys/class/thermal/`

## Reference

- [MLC-LLM Android Docs](https://llm.mlc.ai/docs/deploy/android.html)
- [llama.cpp Android](https://github.com/ggerganov/llama.cpp/tree/master/examples/llama.android)
- [PocketLLM Playbook](https://rakeshtirlangi.github.io/pocket-llm/)
