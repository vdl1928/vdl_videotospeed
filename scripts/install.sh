#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
require_user
source /etc/os-release
# Ubuntu point releases (including 24.04.4) report VERSION_ID=24.04.
[[ "$ID" == ubuntu && "$VERSION_ID" == 24.04 && "$(uname -m)" == x86_64 ]] || { echo 'Supported: Ubuntu 24.04 LTS (including 24.04.4) x86_64'; exit 1; }
[[ "$ROOT" != *[[:space:]%]* ]] || { echo 'Clone into a path without whitespace or %'; exit 1; }
CPU_ONLY="${USE_CPU:-0}"
INSTALL_CUDA=0
for arg in "$@"; do
  case "$arg" in
    --cpu) CPU_ONLY=1 ;;
    --install-cuda-toolkit) INSTALL_CUDA=1 ;;
    *) echo "Unknown option: $arg (supported: --cpu, --install-cuda-toolkit)" >&2; exit 1 ;;
  esac
done
if [[ "$CPU_ONLY" != "1" ]]; then
  if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
    nvidia-smi
  else
    echo 'No NVIDIA GPU detected; proceeding with CPU-only installation (VieNeu-TTS v3 ONNX + CPU Whisper + CPU llama.cpp).'
    CPU_ONLY=1
  fi
else
  echo 'CPU-only mode requested (--cpu).'
fi
export USE_CPU="$CPU_ONLY"
"${SUDO[@]}" apt-get update
"${SUDO[@]}" apt-get install -y python3-venv python3-dev build-essential cmake git curl ffmpeg libsndfile1 libgomp1 pkg-config
if [[ "$CPU_ONLY" != "1" && "$INSTALL_CUDA" == "1" ]]; then
  temp="$(mktemp -d)"
  trap 'rm -rf -- "$temp"' EXIT
  curl --fail --location --retry 3 https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb -o "$temp/cuda-keyring.deb"
  "${SUDO[@]}" dpkg -i "$temp/cuda-keyring.deb"
  "${SUDO[@]}" apt-get update
  "${SUDO[@]}" apt-get install -y cuda-toolkit-12-8
fi
NEW_ENV=0
if [[ ! -f .env ]]; then
  NEW_ENV=1
fi
ensure_app_password
if [[ "$NEW_ENV" == "1" && "$CPU_ONLY" == "1" ]]; then
  sed -i "s/^WHISPER_DEVICE=.*/WHISPER_DEVICE=cpu/" .env
  sed -i "s/^WHISPER_COMPUTE=.*/WHISPER_COMPUTE=int8/" .env
  sed -i "s/^LLAMA_GPU_LAYERS=.*/LLAMA_GPU_LAYERS=0/" .env
  sed -i "s/^TTS_BACKEND=.*/TTS_BACKEND=onnx/" .env
fi
mkdir -p data models
bash scripts/dependencies.sh
bash scripts/build-llama.sh
.venv/bin/python -m unittest discover -s tests -v
# Stage model downloads are resumable; inference never requires an external API.
bash scripts/download-models.sh
user="$(id -un)"
group="$(id -gn)"
for component in worker web; do
  unit="$(mktemp)"
  cat > "$unit" <<EOF
[Unit]
Description=VDL - Video to vietnamese audio $component
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=$user
Group=$group
WorkingDirectory=$ROOT
ExecStart=/bin/bash "$ROOT/scripts/launch.sh" $component
Restart=on-failure
RestartSec=5
KillMode=control-group
TimeoutStopSec=45
UMask=0077
NoNewPrivileges=true
PrivateTmp=true

[Install]
WantedBy=multi-user.target
EOF
  "${SUDO[@]}" install -m 644 "$unit" "/etc/systemd/system/$SERVICE-$component.service"
  rm -f -- "$unit"
done
"${SUDO[@]}" systemctl daemon-reload
"${SUDO[@]}" systemctl enable "$SERVICE-worker" "$SERVICE-web"
bash scripts/start.sh
echo 'Installed. Open http://localhost:8080 (or your LAN/VPN IP: http://<server-ip>:8080). See README for remote access.'
if [[ -n "$GENERATED_APP_PASSWORD" ]]; then
  echo '============================================================'
  echo "  Login Username : admin"
  echo "  Login Password : $GENERATED_APP_PASSWORD"
  echo "  (Saved in .env as APP_PASSWORD)"
  echo '============================================================'
fi
