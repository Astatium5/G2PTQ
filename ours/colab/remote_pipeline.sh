#!/bin/bash
# Runs ON the Colab VM. Sets up both environments and runs the pipeline unattended.
#
#   bash ours/colab/remote_pipeline.sh all            # setup + steps 00..05 (default)
#   bash ours/colab/remote_pipeline.sh setup          # environments only
#   bash ours/colab/remote_pipeline.sh setup rtn      # RTN baselines only (scripts/ours/06_rtn.sh)
#   bash ours/colab/remote_pipeline.sh 02 03          # selected steps
#
# Decisions that are manual in the step-by-step workflow are automatic here:
#   after 02: the uniform baseline is size-matched to the chosen bit map (auto_config.py uniform)
#   in 03:    with SWEEP=1, lambda/mode are tuned on held-out KL (auto_config.py tw); otherwise config.sh values
#   in 04:    each model is evaluated on IFEval right after quantization, then its checkpoint is deleted
# If /content/g2ptq_results.tgz exists (uploaded by autorun.sh after a lost session), it is restored
# first and finished work is skipped. Progress: /content/g2ptq_state/status, log: stdout.
set -uo pipefail
COLAB_ROOT=${COLAB_ROOT:-/content}
cd "$(dirname "$0")/../.."
REPO=$(pwd)
STATE=${COLAB_ROOT}/g2ptq_state
QUANT_VENV=${COLAB_ROOT}/venv-quant
EVAL_VENV=${COLAB_ROOT}/venv-eval
export PY_EVAL=${EVAL_VENV}/bin/python
SWEEP=${SWEEP:-0}
mkdir -p ${STATE}

log() { echo "[$(date '+%F %T')] $*"; }
status() { echo "$*" > ${STATE}/status; log "STATUS: $*"; }
fail() { status "failed:$1"; exit 1; }

restore() {
  local tgz=${COLAB_ROOT}/g2ptq_results.tgz
  [ -f ${tgz} ] && [ ! -f ${STATE}/restored ] || return 0
  log "Restoring previous results from ${tgz}"
  tar xzf ${tgz} -C ${COLAB_ROOT} --exclude='g2ptq_run.log' && touch ${STATE}/restored
}

setup() {
  [ -f ${STATE}/setup_done ] && { log "Setup already done"; return 0; }
  status "running:setup"
  if [ "${DRY_RUN:-0}" = 1 ]; then log "[dry-run] setup"; sleep "${DRY_SLEEP:-1}"; touch ${STATE}/setup_done; return 0; fi
  command -v uv >/dev/null || pip install -q uv || return 1
  nvidia-smi --query-gpu=name,memory.total --format=csv || return 1
  # Quantization environment (Python 3.12, pinned torch)
  uv venv ${QUANT_VENV} --python 3.12 -q || return 1
  # TORCH_BACKEND picks PyTorch's CUDA build (cu126 / cu130 / ...); it must match the nvcc used below
  uv pip install -q --python ${QUANT_VENV}/bin/python -r requirements.txt --torch-backend=${TORCH_BACKEND:-auto} || return 1
  uv pip install -q --python ${QUANT_VENV}/bin/python packaging ninja wheel "setuptools<81" || return 1
  echo "CUDA_HOME=${CUDA_HOME:-unset}"; nvcc --version | tail -2
  ${QUANT_VENV}/bin/python -c "import torch; print('torch', torch.__version__, 'built for CUDA', torch.version.cuda)"
  MAX_JOBS=8 uv pip install --python ${QUANT_VENV}/bin/python --no-build-isolation \
    ./third-party/fast-hadamard-transform || return 1
  CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=8 uv pip install --python ${QUANT_VENV}/bin/python \
    --no-build-isolation ./third-party/causal-conv1d || return 1
  ${QUANT_VENV}/bin/python -c "import torch, transformers, fla, causal_conv1d, fast_hadamard_transform; \
print('quant env OK: torch', torch.__version__, 'transformers', transformers.__version__, torch.cuda.get_device_name())" || return 1
  # Evaluation environment (vLLM)
  uv venv ${EVAL_VENV} --python 3.12 -q || return 1
  uv pip install -q --python ${PY_EVAL} vllm -r ours/requirements-eval.txt || return 1
  ${PY_EVAL} -c "import vllm, lm_eval; print('eval env OK: vllm', vllm.__version__)" || return 1
  touch ${STATE}/setup_done
}

step() {  # $1 = step id; skipped if already done (except 00, which re-downloads the model on a new VM)
  local id=$1
  if [ "${id}" != 00 ] && [ -f ${STATE}/done_${id} ]; then log "Step ${id} already done"; return 0; fi
  status "running:${id}"
  if [ "${DRY_RUN:-0}" = 1 ]; then dry_step "${id}"; return $?; fi
  set +u; source ${QUANT_VENV}/bin/activate; set -u
  case ${id} in
    00) bash scripts/ours/00_prepare.sh ;;
    01) bash scripts/ours/01_check_run.sh && [ -f outputs/*/check_g2ptq/metrics.json ] ;;
    02) bash scripts/ours/02_bit_search.sh && python ours/colab/auto_config.py uniform ;;
    03) if [ "${SWEEP}" = 1 ]; then bash scripts/ours/03_token_weights.sh --sweep && python ours/colab/auto_config.py tw || return 1; fi
        bash scripts/ours/03_token_weights.sh ;;
    04) EVAL_AFTER=1 DELETE_DEQUANT=1 bash scripts/ours/04_grid.sh ;;
    05) bash scripts/ours/05_eval.sh ;;
    rtn) bash scripts/ours/06_rtn.sh ;;
    *) log "Unknown step ${id}"; return 1 ;;
  esac
  local rc=$?
  set +u; deactivate 2>/dev/null || true; set -u
  [ ${rc} = 0 ] && touch ${STATE}/done_${id}
  return ${rc}
}

dry_step() {  # offline rehearsal of the control flow (used by tests/test_colab_autorun.sh)
  log "[dry-run] step $1"
  if [ "$1" = "${DRY_DIE_AT:-}" ] && [ ! -f "${DRY_DIE_FLAG}" ]; then  # simulate the VM going away once
    touch "${DRY_DIE_FLAG}" "${COLAB_ROOT}/.dead"; sleep 100000
  fi
  sleep "${DRY_SLEEP:-1}"
  [ "$1" = "${DRY_FAIL_AT:-}" ] && return 1
  mkdir -p outputs/dryrun && echo "step $1 ran on $(date +%s%N)" > outputs/dryrun/step_$1.txt
  touch ${STATE}/done_$1
}

ARGS=("$@"); [ ${#ARGS[@]} -gt 0 ] || ARGS=(all)
[ "${ARGS[0]}" = all ] && ARGS=(setup 00 01 02 03 04 05)

restore
for a in "${ARGS[@]}"; do
  if [ "${a}" = setup ]; then setup || fail setup; else step "${a}" || fail "${a}"; fi
done
status "done"
