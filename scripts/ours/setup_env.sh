#!/bin/bash
# Create the two Python environments the pipeline needs, on a Linux machine with an NVIDIA GPU.
#
#   bash scripts/ours/setup_env.sh                 # environments in ./.venvs
#   VENV_DIR=/scratch/me/venvs TORCH_BACKEND=cu126 bash scripts/ours/setup_env.sh
#
# 1. Quantization environment (requirements.txt, Python 3.12) plus the two CUDA extensions built from
#    third-party/: fast-hadamard-transform and causal-conv1d. Building them needs nvcc (a CUDA toolkit whose
#    version matches TORCH_BACKEND, e.g. CUDA 12.x -> cu126, CUDA 13.x -> cu130/cu132), gcc >= 9 and Python
#    headers (uv's managed Python has them).
# 2. Evaluation environment with vLLM (it pins its own torch, so it is kept separate) for IFEval and the
#    self-generated calibration data.
#
# Afterwards:   source ${VENV_DIR}/venv-quant/bin/activate && export PY_EVAL=${VENV_DIR}/venv-eval/bin/python
set -euo pipefail
cd "$(dirname "$0")/../.."

VENV_DIR=${VENV_DIR:-./.venvs}
QUANT=${VENV_DIR}/venv-quant
EVAL=${VENV_DIR}/venv-eval
TORCH_BACKEND=${TORCH_BACKEND:-auto}
export MAX_JOBS=${MAX_JOBS:-8}

command -v uv >/dev/null || { echo "Install uv first: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv
nvcc --version | tail -1
# Compile the extensions only for this GPU (faster), unless already set
if [ -z "${TORCH_CUDA_ARCH_LIST:-}" ]; then
  export TORCH_CUDA_ARCH_LIST=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
fi

git submodule update --init --recursive third-party 2>/dev/null || true

uv venv "${QUANT}" --python 3.12 -q --clear
uv pip install -q --python "${QUANT}/bin/python" -r requirements.txt --torch-backend="${TORCH_BACKEND}"
uv pip install -q --python "${QUANT}/bin/python" packaging ninja wheel "setuptools<81"
"${QUANT}/bin/python" -c "import torch; print('torch', torch.__version__, 'built for CUDA', torch.version.cuda)"
uv pip install --python "${QUANT}/bin/python" --no-build-isolation ./third-party/fast-hadamard-transform
CAUSAL_CONV1D_FORCE_BUILD=TRUE uv pip install --python "${QUANT}/bin/python" --no-build-isolation \
  ./third-party/causal-conv1d
"${QUANT}/bin/python" -c "import torch, transformers, fla, causal_conv1d, fast_hadamard_transform; \
print('quant env OK:', torch.cuda.get_device_name())"

uv venv "${EVAL}" --python 3.12 -q --clear
uv pip install -q --python "${EVAL}/bin/python" vllm -r ours/requirements-eval.txt
"${EVAL}/bin/python" -c "import vllm, lm_eval; print('eval env OK: vllm', vllm.__version__)"

echo "Done. Next:  source ${QUANT}/bin/activate && export PY_EVAL=${EVAL}/bin/python"
