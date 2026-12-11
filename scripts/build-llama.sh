#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
CPU_ONLY="${USE_CPU:-0}"
if [[ "${1:-}" == --cpu ]]; then
  CPU_ONLY=1
fi
export PATH="/usr/local/cuda-12.8/bin:$PATH"
if [[ "$CPU_ONLY" != "1" ]]; then
  if ! (command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1 && command -v nvcc >/dev/null); then
    echo 'CUDA/nvcc not found; building llama.cpp for CPU-only execution.'
    CPU_ONLY=1
  fi
fi
mkdir -p vendor
# Pin the runtime tag; app updates do not silently change the inference engine.
LLAMA_REF="${LLAMA_REF:-b6650}"
if [[ ! -d vendor/llama.cpp/.git ]]; then
  git clone --depth 1 --branch "$LLAMA_REF" https://github.com/ggml-org/llama.cpp.git vendor/llama.cpp
fi
if [[ "$CPU_ONLY" == "1" ]]; then
  cmake -S vendor/llama.cpp -B vendor/llama.cpp/build -DGGML_CUDA=OFF \
    -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
else
  cmake -S vendor/llama.cpp -B vendor/llama.cpp/build -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
fi
cmake --build vendor/llama.cpp/build --target llama-server -j "${BUILD_JOBS:-2}"
