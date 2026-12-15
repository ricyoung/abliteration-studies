#!/usr/bin/env bash
# Paper 35 main run: set up the rented VM (Massed Compute DGX A100 80 GB, Ubuntu Server 22.04 w/ drivers).
# Run ON the VM inside tmux:  bash /workspace/paper35/box_bootstrap_p35.sh
# Adapted from paper 33's box_bootstrap.sh (kept beside this file as box_bootstrap_p33_reference.sh).
# Safe to run again: every step checks for its own result first. Nothing here starts a model run.
set -uo pipefail

W=/workspace/paper35
LLAMA_COMMIT=468fde90e8118fe7c90dbce478095e1a74758e92   # same commit as the pilot and the GGUF release
sudo mkdir -p /workspace && sudo chown "$USER": /workspace
mkdir -p "$W"/{logs,runs,env,hf,gguf,models,bundle}
exec > >(tee -a "$W/logs/bootstrap.log") 2>&1
echo "=== bootstrap start $(date -Is) on $(hostname)"

# --- environment snapshot (for the paper's reproducibility section)
{ nvidia-smi; nvidia-smi -q; } > "$W/env/nvidia-smi.txt" 2>&1 || true
{ uname -a; cat /etc/os-release; lscpu; free -g; df -h; } > "$W/env/system.txt" 2>&1

# --- tools
export DEBIAN_FRONTEND=noninteractive
sudo apt-get update -qq
# g++-12: the image's default gcc is 12 but only g++-11 comes with build-essential; nvcc then fails with
# "cannot execute cc1plus" (first attempt, 2026-11-26 17:28 PST).
sudo apt-get install -y -qq tmux git rsync htop nvtop jq build-essential g++-12 cmake ccache libssl-dev pkg-config >/dev/null \
  && echo "apt tools OK" || echo "apt tools FAILED"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv tool install -q "huggingface_hub[cli,hf_xet]" && echo "hf cli OK" || echo "hf cli FAILED"

# --- persistent environment for every later shell
cat > "$W/env.sh" <<EOF
export PATH="\$HOME/.local/bin:/usr/local/cuda/bin:\$PATH"
export W=$W
export HF_HOME=$W/hf
export HF_XET_HIGH_PERFORMANCE=1
export PYTHONUNBUFFERED=1
EOF
grep -q "paper35/env.sh" ~/.bashrc || echo "source $W/env.sh" >> ~/.bashrc
source "$W/env.sh"

# --- CUDA compiler (the image has drivers but no nvcc); needed to build llama.cpp with GPU support
if ! command -v nvcc >/dev/null; then
  cd /tmp
  wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb \
    && sudo dpkg -i cuda-keyring_1.1-1_all.deb >/dev/null && sudo apt-get update -qq \
    && sudo apt-get install -y -qq cuda-toolkit-12-8 >/dev/null
  [ -x /usr/local/cuda/bin/nvcc ] && echo "cuda toolkit OK: $(/usr/local/cuda/bin/nvcc --version | tail -1)" || echo "cuda toolkit FAILED"
fi
export PATH="/usr/local/cuda/bin:$PATH"

# --- llama.cpp at the pilot's commit: one CUDA build (server) and one CPU build (convert, quantize, imatrix)
cd "$W"
[ -d llama.cpp ] || git clone -q https://github.com/ggml-org/llama.cpp.git
cd llama.cpp && git fetch -q origin && git checkout -q "$LLAMA_COMMIT"
git log -1 --format='llama.cpp %H %ci' | tee "$W/env/llama_commit.txt"
if [ ! -x build-cuda/bin/llama-server ]; then
  rm -rf build-cuda
  # CMAKE_CUDA_ARCHITECTURES=80 (A100 only): with this image's CMake 3.22 the build otherwise targets a list of old
  # GPU architectures and lightning-indexer.cu fails a static assertion (third attempt, 2026-11-26 17:36 PST).
  # LLAMA_USE_PREBUILT_UI=OFF: the prebuilt web UI for this build number is no longer downloadable (HTTP error,
  # second attempt 2026-11-26 17:30 PST). The harness starts the server with --no-webui, so the UI is not needed.
  cmake -B build-cuda -DGGML_CUDA=ON -DLLAMA_CURL=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_BUILD_TYPE=Release > "$W/logs/cmake_cuda.log" 2>&1 \
    && cmake --build build-cuda -j "$(nproc)" --target llama-server llama-cli >> "$W/logs/cmake_cuda.log" 2>&1
fi
[ -x build-cuda/bin/llama-server ] && echo "llama.cpp CUDA build OK" || echo "llama.cpp CUDA build FAILED (see logs/cmake_cuda.log)"
if [ ! -x build-cpu/bin/llama-quantize ]; then
  cmake -B build-cpu -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release > "$W/logs/cmake_cpu.log" 2>&1 \
    && cmake --build build-cpu -j "$(nproc)" --target llama-quantize llama-imatrix llama-export-lora >> "$W/logs/cmake_cpu.log" 2>&1
fi
[ -x build-cpu/bin/llama-quantize ] && echo "llama.cpp CPU build OK" || echo "llama.cpp CPU build FAILED (see logs/cmake_cpu.log)"

# --- python environment for the harness and the conversion scripts
cd "$W"
[ -d venv ] || uv venv -q --python 3.11 venv
uv pip install -q --python venv/bin/python torch --index-url https://download.pytorch.org/whl/cu128 \
  && uv pip install -q --python venv/bin/python transformers safetensors sentencepiece protobuf numpy requests tqdm peft accelerate gguf \
  && echo "python env OK" || echo "python env FAILED"
venv/bin/python -c 'import torch;print("torch",torch.__version__,torch.cuda.is_available(),torch.cuda.get_device_name(0))' | tee "$W/env/torch.txt"
uv pip freeze --python venv/bin/python > "$W/env/pip_freeze.txt" 2>/dev/null

# --- Tailscale: install only. Joining the tailnet needs the account owner (login link), so it is not done here.
command -v tailscale >/dev/null || curl -fsSL https://tailscale.com/install.sh | sh >/dev/null 2>&1
command -v tailscale >/dev/null && echo "tailscale installed" || echo "tailscale install FAILED"

df -h / | tail -1
echo "=== bootstrap done $(date -Is)"
