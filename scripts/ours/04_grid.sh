#!/bin/bash
# Main experiment: 2x2 (uniform / type-aware bits) x (plain / token-weighted G2PTQ) x 3 calibration sets,
# plus GPTQ baselines (uniform and type-aware) x 3 calibration sets. Finished runs are skipped.
#   bash scripts/ours/04_grid.sh [calibration set ...]   # default: all of CALIB_SETS
# EVAL_AFTER=1 runs IFEval right after each model; DELETE_DEQUANT=1 then deletes its ~9 GB
# dequantized checkpoint (keeps disk use flat and makes every finished run self-contained).
set -euo pipefail
source scripts/ours/config.sh
SETS=("$@"); [ ${#SETS[@]} -gt 0 ] || SETS=("${CALIB_SETS[@]}")
EVAL_AFTER=${EVAL_AFTER:-0}
DELETE_DEQUANT=${DELETE_DEQUANT:-0}

run() {  # $1 = exp name, rest = ptq.py args
  local exp=$1; shift
  local dir="${OUT}/${MODEL_NAME}/${exp}"
  if [ -f "${dir}/metrics.json" ]; then echo "skip ${exp} (quantized)"; else ${LAUNCH} ${COMMON} --exp ${exp} "$@"; fi
  if [ "${EVAL_AFTER}" = 1 ] && [ ! -f "${dir}/ifeval/summary.json" ] && [ -d "${dir}/dequant_model" ]; then
    ${PY_EVAL} ours/eval/ifeval_vllm.py --model "${dir}/dequant_model" --out_dir "${dir}/ifeval"
  fi
  if [ "${DELETE_DEQUANT}" = 1 ] && [ -f "${dir}/ifeval/summary.json" ]; then rm -rf "${dir}/dequant_model"; fi
}

for calib in "${SETS[@]}"; do
  tw=$(tw_path ${calib})
  [ -f "${tw}" ] || { echo "Missing ${tw}: run scripts/ours/03_token_weights.sh" >&2; exit 1; }
  run g2ptq_uniform_${calib}      ${G2PTQ_ARGS} $(uniform_args)   --dataset ${calib}
  run g2ptq_typeaware_${calib}    ${G2PTQ_ARGS} $(typeaware_args) --dataset ${calib}
  run g2ptq_uniform_tw_${calib}   ${G2PTQ_ARGS} $(uniform_args)   --dataset ${calib} --token_weights ${tw}
  run g2ptq_typeaware_tw_${calib} ${G2PTQ_ARGS} $(typeaware_args) --dataset ${calib} --token_weights ${tw}
  run gptq_uniform_${calib}       ${GPTQ_ARGS}  $(uniform_args)   --dataset ${calib}
  run gptq_typeaware_${calib}     ${GPTQ_ARGS}  $(typeaware_args) --dataset ${calib}
done
