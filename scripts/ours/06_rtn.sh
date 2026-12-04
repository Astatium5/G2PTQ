#!/bin/bash
# RTN baselines at the same sizes as the grid: uniform 3-bit g32 (3.5 bpw) and the searched type-aware
# map at g128 (3.49 bpw), each with clipped scales (--w_clip, as in the grid; rtnclip_*) and with plain
# min-max scales (rtn_*). Needs only the model and wikitext (no calibration build). Finished runs are skipped.
# On machines with less than ~110 GB of RAM, add --offload_extra_cpu_mem 4e9 to the quantization command.
set -euo pipefail
source scripts/ours/config.sh

[ -f "${MODEL}/config.json" ] || hf download Qwen/Qwen3.5-4B --local-dir "${MODEL}"
[ -d ./datasets/wikitext/wikitext-2-raw-v1 ] || \
  hf download Salesforce/wikitext --repo-type dataset --local-dir ./datasets/wikitext
${PY_EVAL} -c "import nltk; nltk.download('punkt_tab', quiet=True)"

MAP=outputs/bit_search/best_bits_map.json
if [ ! -f ${MAP} ]; then
  mkdir -p outputs/bit_search
  echo '{"^linear_attn\\.": 4, "^self_attn\\.": 4, "^mlp\\.": 3}' > ${MAP}
fi
# Held-out instruction set only if it was built (step 00); IFEval is the main metric either way
EVALS=wikitext2; [ -f ./datasets/calib/calib_heldout_if.jsonl ] && EVALS="${EVAL_SETS[*]}"

for spec in "rtnclip_uniform|--w_clip --w_bits 3 --w_groupsize 32" \
            "rtnclip_typeaware|--w_clip --w_bits 4 --w_groupsize 128 --w_bits_map ${MAP}" \
            "rtn_uniform|--w_bits 3 --w_groupsize 32" \
            "rtn_typeaware|--w_bits 4 --w_groupsize 128 --w_bits_map ${MAP}"; do
  name=${spec%%|*}; args=${spec#*|}; dir=${OUT}/${MODEL_NAME}/${name}
  if [ -f ${dir}/ifeval/summary.json ]; then
    echo "${name}: already done"; continue
  fi
  echo "=== ${name} ==="
  [ -f ${dir}/dequant_model/config.json ] || \
    ${LAUNCH} --model ${MODEL} --exp ${name} --w_method rtn ${args} --dataset wikitext2 \
      --nsamples ${NSAMPLES} --seq_len ${SEQ_LEN} --eval_datasets ${EVALS} --deterministic \
      --save_dequant_model --output_dir ${OUT} --cache_dir ${CACHE}
  ${PY_EVAL} ours/eval/ifeval_vllm.py --model ${dir}/dequant_model --out_dir ${dir}/ifeval
  rm -rf ${dir}/dequant_model
done
echo "=== RTN DONE ==="
