#!/bin/bash
# The full pipeline as one Slurm job on CU Boulder's Alpine cluster (one A100 80GB), as we ran it.
# Adjust the account/partition/QoS lines and the CUDA toolkit path for another cluster.
#
#   sbatch scripts/ours/alpine.sbatch            # from the repo root, on a login node
#   squeue -u $USER; tail -f /scratch/alpine/$USER/g2ptq/slurm-<jobid>.out
#
# Total: about a day of GPU time (18 quantized models, 23 IFEval runs, the bit search and the RTN baselines).
#SBATCH --job-name=g2ptq
#SBATCH --account=ucb-general
#SBATCH --partition=aa100
#SBATCH --qos=gpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --gres=gpu:a100_80gb:1
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/alpine/%u/g2ptq/slurm-%j.out
set -euo pipefail

# Alpine's newest CUDA module was 12.1, too old for current PyTorch wheels, so we installed CUDA 12.6 into
# scratch with micromamba:  micromamba create -p $SCRATCH_CUDA -c nvidia/label/cuda-12.6.3 -c conda-forge cuda-toolkit
# Its headers and libraries sit under targets/x86_64-linux, hence the extra paths below.
module purge
module load gcc/13.2.0                      # the system gcc 8 cannot compile C++20
export CC=$(which gcc) CXX=$(which g++) CUDAHOSTCXX=$(which g++)
export CUDA_HOME=${SCRATCH_CUDA:-/scratch/alpine/$USER/cuda-12.6} TORCH_BACKEND=cu126 TORCH_CUDA_ARCH_LIST=8.0
T=${CUDA_HOME}/targets/x86_64-linux
export CPATH=${T}/include:${CPATH:-} LIBRARY_PATH=${T}/lib:${T}/lib/stubs:${LIBRARY_PATH:-}
export PATH=${CUDA_HOME}/bin:${PATH} LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${CUDA_HOME}/lib:${T}/lib:${LD_LIBRARY_PATH:-}

# The 2 GB home quota fills up fast: keep every cache on scratch
WORK=/scratch/alpine/$USER/g2ptq
export XDG_CACHE_HOME=${WORK}/.cache UV_CACHE_DIR=${WORK}/.cache/uv UV_PYTHON_INSTALL_DIR=${WORK}/.uv-python \
       HF_HOME=${WORK}/.cache/huggingface TMPDIR=${WORK}/tmp UV_PYTHON_PREFERENCE=only-managed
mkdir -p ${TMPDIR}
cd "${SLURM_SUBMIT_DIR}"

export VENV_DIR=${WORK}/venvs
[ -x ${VENV_DIR}/venv-quant/bin/python ] || bash scripts/ours/setup_env.sh
set +u; source ${VENV_DIR}/venv-quant/bin/activate; set -u
export PY_EVAL=${VENV_DIR}/venv-eval/bin/python

bash scripts/ours/00_prepare.sh                 # model, data, calibration sets, self-generated set
bash scripts/ours/01_check_run.sh               # small G2PTQ run + 50-prompt IFEval (go/no-go)
bash scripts/ours/02_bit_search.sh              # Idea 1: sensitivity + budgeted search -> best_bits_map.json
bash scripts/ours/03_token_weights.sh           # Idea 2: token weights per calibration set
EVAL_AFTER=1 DELETE_DEQUANT=1 bash scripts/ours/04_grid.sh   # 18 models, each evaluated then deleted
bash scripts/ours/05_eval.sh                    # BF16 IFEval, results.csv, pooled bootstraps
bash scripts/ours/06_rtn.sh                     # RTN baselines (clipped and min-max scales)
