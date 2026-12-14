#!/usr/bin/env bash
# Training box for yev3: Qwen4-35B-A3B on the Stage 1c recipe and data (the yev2 recipe, base swapped). Ubuntu 22.04
# Deep Learning Base AMI, NVIDIA RTX PRO 6000 Blackwell (sm_120), the AMI's CUDA 13.0, Python 3.12 from uv.
# Qwen4 needs transformers >= 5.26 (qwen4_moe) and ships its tokenizer as code, which imports tiktoken and xgrammar;
# yev loads it with trust_remote_code (src/yev/train/tokenizer.py). The base is pinned to one Hub revision.
set -euo pipefail

CUDA_VERSION=13.0
TORCH_INDEX=https://download.pytorch.org/whl/cu130
CUDA_ARCH="${CUDA_ARCH:-12.0}"
QWEN4_REPO=Qwen/Qwen4-35B-A3B
QWEN4_REV=c93e56b88723044caa5fb44d752795e41f7a0cc8
QWEN4_DIR="$HOME/models/Qwen4-35B-A3B"
QWEN4_FP8_REPO=Qwen/Qwen4-35B-A3B-FP8  # the base yev3 trains on: the bf16 one (113.6 GB) does not fit 96 GB to train
QWEN4_FP8_REV=96ea0a8503cae69ab63ba4710bce595e50d2998e
QWEN4_FP8_DIR="$HOME/models/Qwen4-35B-A3B-FP8"

command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
[ -d ~/venv ] || uv venv --python 3.12 ~/venv
export VIRTUAL_ENV=~/venv PATH="$HOME/venv/bin:$PATH"
uv pip install -U pip wheel setuptools ninja
uv pip install torch --index-url "$TORCH_INDEX"
uv pip install 'transformers>=5.26' 'peft>=0.17' 'accelerate>=1.0' 'tensorboard>=2.17' \
  datasets huggingface_hub safetensors nvidia-ml-py flash-linear-attention tiktoken xgrammar

export CUDA_HOME="/usr/local/cuda-$CUDA_VERSION" PATH="/usr/local/cuda-$CUDA_VERSION/bin:$PATH"
export TORCH_CUDA_ARCH_LIST="$CUDA_ARCH" CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=6
python -c 'import causal_conv1d' 2>/dev/null || uv pip install --no-build-isolation --no-cache causal-conv1d

python - <<'PY'
import torch
from causal_conv1d import causal_conv1d_fn
import fla  # noqa: F401
x = torch.randn(1, 64, 128, device="cuda", dtype=torch.bfloat16)
w = torch.randn(64, 4, device="cuda", dtype=torch.bfloat16)
assert causal_conv1d_fn(x, w).shape == x.shape
print("fast kernels ok on", torch.cuda.get_device_name())
PY

uv pip install -e ~/yev
mkdir -p ~/models
hf download "$QWEN4_REPO" --revision "$QWEN4_REV" --local-dir "$QWEN4_DIR"
hf download "$QWEN4_FP8_REPO" --revision "$QWEN4_FP8_REV" --local-dir "$QWEN4_FP8_DIR"
for d in "$QWEN4_DIR" "$QWEN4_FP8_DIR"; do python - "$d" <<'PY'
import sys
from yev.train.data import letter_token_ids, prompt_ids
from yev.train.tokenizer import load_tokenizer
t = load_tokenizer(sys.argv[1])
assert type(t).__name__ == "Qwen4Tokenizer", type(t).__name__
letter_token_ids(t, 10)
ids = prompt_ids(t, [{"role": "user", "content": "x"}])
assert t.decode(ids).endswith("<|im_start|>assistant\n<think></think>"), repr(t.decode(ids[-8:]))
print("qwen4 tokenizer ok:", sys.argv[1])
PY
done
echo SETUP_OK
