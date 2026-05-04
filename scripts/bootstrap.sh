#!/usr/bin/env bash
# Bootstrap script for llama-chat on Amazon Linux 2023 EC2.
# Idempotent — safe to re-run.
set -euo pipefail

LLAMA_DIR="$HOME/llama.cpp"
MODELS_DIR="$HOME/models"
APP_DIR="$HOME/llama-chat"
MODEL_FILE="Llama-3.2-3B-Instruct-Q4_K_M.gguf"
# bartowski's quants are the de-facto standard for community GGUFs:
HF_REPO="bartowski/Llama-3.2-3B-Instruct-GGUF"

echo ">>> [1/7] System packages"
sudo dnf -y update
# --allowerasing lets dnf swap curl-minimal (default on AL2023) for full
# curl when libcurl-devel pulls in libcurl. Without it, dnf aborts on
# the curl-minimal vs curl conflict.
sudo dnf -y install --allowerasing \
    gcc gcc-c++ make cmake git tar wget \
    pkgconf-pkg-config \
    python3 python3-pip python3-devel \
    libcurl-devel openssl-devel sqlite

echo ">>> [2/7] Build llama.cpp (CPU, native ISA — uses AVX2/AVX-512 if present)"
if [ ! -d "$LLAMA_DIR" ]; then
    git clone https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
fi
cd "$LLAMA_DIR"
git pull --ff-only
cmake -B build \
    -DGGML_NATIVE=ON \
    -DLLAMA_CURL=ON \
    -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j"$(nproc)" \
    --target llama-server llama-cli

echo ">>> [3/7] Download Llama 3.2 3B Instruct Q4_K_M (~2 GB)"
mkdir -p "$MODELS_DIR"
if [ ! -f "$MODELS_DIR/$MODEL_FILE" ]; then
    wget --show-progress -O "$MODELS_DIR/$MODEL_FILE" \
        "https://huggingface.co/${HF_REPO}/resolve/main/${MODEL_FILE}?download=true"
fi
ls -lh "$MODELS_DIR/$MODEL_FILE"

echo ">>> [4/7] Python venv for FastAPI app"
mkdir -p "$APP_DIR/kv-slots"
cd "$APP_DIR"
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip
pip install -r app/requirements.txt
pip install uvloop httptools  # used by uvicorn flags

echo ">>> [5/7] Install systemd units"
sudo cp "$APP_DIR/configs/llama-server.service" /etc/systemd/system/
sudo cp "$APP_DIR/configs/llama-chat.service"   /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable llama-server llama-chat

echo ">>> [6/7] Tune kernel for memory pressure"
# T2 has 16 GiB and we want the model staying resident. Lower swappiness
# so the kernel only swaps under real pressure, not opportunistically.
echo 'vm.swappiness = 10' | sudo tee /etc/sysctl.d/99-llama-chat.conf
sudo sysctl --system >/dev/null

echo ">>> [7/7] Start services"
sudo systemctl restart llama-server
echo "Waiting for llama-server to load the model..."
for i in $(seq 1 60); do
    if curl -fsS http://127.0.0.1:8080/health >/dev/null 2>&1; then
        echo "  llama-server is up after ${i}s"
        break
    fi
    sleep 1
done
sudo systemctl restart llama-chat

echo ""
echo "── Done ───────────────────────────────────────────────"
echo " sudo systemctl status llama-server llama-chat"
echo " journalctl -u llama-server -f"
echo " journalctl -u llama-chat -f"
echo ""
echo " curl http://127.0.0.1:8000/health"
echo ""
