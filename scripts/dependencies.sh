#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
CPU_ONLY="${USE_CPU:-0}"
if [[ "${1:-}" == --cpu ]]; then
  CPU_ONLY=1
elif [[ "$CPU_ONLY" != "1" ]] && ! (command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1); then
  CPU_ONLY=1
fi
for env in .venv .venv-stt .venv-tts; do
  [[ -x "$env/bin/python" ]] || python3 -m venv "$env"
  "$env/bin/python" -m pip install --upgrade 'pip==25.1.1'
done
.venv/bin/python -m pip install -r requirements.txt
if [[ "$CPU_ONLY" == "1" ]]; then
  echo 'Installing CPU-only dependencies (no CUDA wheels)...'
  .venv-stt/bin/python -m pip install -r requirements.txt -r requirements-stt.txt
  .venv-tts/bin/python -m pip install 'torch==2.8.0' 'torchaudio==2.8.0' --index-url https://download.pytorch.org/whl/cpu
  .venv-tts/bin/python -m pip install -r requirements.txt -r requirements-tts.txt
else
  .venv-stt/bin/python -m pip install -r requirements.txt -r requirements-stt.txt \
    'nvidia-cublas-cu12==12.8.4.1' 'nvidia-cudnn-cu12==9.10.2.21'
  .venv-tts/bin/python -m pip install 'torch==2.8.0' 'torchaudio==2.8.0' --index-url https://download.pytorch.org/whl/cu128
  .venv-tts/bin/python -m pip install -r requirements.txt -r requirements-tts.txt
fi
# Fail installation rather than discovering dependency conflicts during a film.
for env in .venv .venv-stt .venv-tts; do "$env/bin/python" -m pip check; done
