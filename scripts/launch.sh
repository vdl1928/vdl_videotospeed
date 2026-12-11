#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
# Discover pip-packaged CUDA libraries for CTranslate2 in the STT environment (if installed).
CUDA_LIBS="$(find "$ROOT/.venv-stt/lib" -type d \( -path '*/nvidia/cublas/lib' -o -path '*/nvidia/cudnn/lib' \) -print 2>/dev/null | paste -sd: -)"
EXTRA_LD=""
[[ -n "$CUDA_LIBS" ]] && EXTRA_LD="${CUDA_LIBS}"
[[ -d /usr/local/cuda-12.8/lib64 ]] && EXTRA_LD="${EXTRA_LD:+${EXTRA_LD}:}/usr/local/cuda-12.8/lib64"
if [[ -n "$EXTRA_LD" ]]; then
  export LD_LIBRARY_PATH="${EXTRA_LD}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export PYTHONUNBUFFERED=1
export HF_HOME="$ROOT/models/huggingface"
if [[ "${1:-}" == worker ]]; then
  exec "$ROOT/.venv/bin/python" -m app.runner
else
  exec "$ROOT/.venv/bin/python" -m app.serve
fi
