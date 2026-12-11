#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
ffmpeg -version | head -n 1
export HF_HOME="$ROOT/models/huggingface"
HAS_GPU=0
if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
  HAS_GPU=1
else
  echo 'GPU: Not detected (running in CPU-only mode)'
fi
if [[ "$HAS_GPU" == "1" ]]; then
  .venv-tts/bin/python -c 'import torch; print("Torch:", torch.__version__, "CUDA:", torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name()); x=torch.ones(1024,device="cuda"); print("CUDA tensor:", x.sum().item())'
  CUDA_LIBS="$(find "$ROOT/.venv-stt/lib" -type d \( -path '*/nvidia/cublas/lib' -o -path '*/nvidia/cudnn/lib' \) -print 2>/dev/null | paste -sd: -)"
  if [[ -n "$CUDA_LIBS" ]]; then
    export LD_LIBRARY_PATH="${CUDA_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
  .venv-stt/bin/python -c 'import ctranslate2; print("CTranslate2:", ctranslate2.__version__); print("GPU types:", ctranslate2.get_supported_compute_types("cuda")); import faster_whisper; print("faster-whisper:", faster_whisper.__version__)'
else
  .venv-tts/bin/python -c 'import torch; print("Torch (CPU):", torch.__version__, "CUDA:", torch.cuda.is_available()); from vieneu import Vieneu; print("VieNeu-TTS v3 SDK ready (ONNX CPU mode)")'
  .venv-stt/bin/python -c 'import ctranslate2; print("CTranslate2:", ctranslate2.__version__); print("CPU types:", ctranslate2.get_supported_compute_types("cpu")); import faster_whisper; print("faster-whisper:", faster_whisper.__version__)'
fi
test -x vendor/llama.cpp/build/bin/llama-server
test -s models/Qwen3-8B-Q4_K_M.gguf
echo 'Basic runtime checks passed. A real short-video job is still required to validate all models.'
