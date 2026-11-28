#!/bin/bash
# Download the model and datasets, build the calibration sets, generate the self-generated set.
# Run from the repo root on the GPU machine (needs Hugging Face access). Finished parts are skipped.
set -euo pipefail
source scripts/ours/config.sh

[ -f "${MODEL}/config.json" ] || hf download Qwen/Qwen3.5-4B --local-dir "${MODEL}"
[ -d ./datasets/wikitext/wikitext-2-raw-v1 ] || \
  hf download Salesforce/wikitext --repo-type dataset --local-dir ./datasets/wikitext

# IFEval checkers need NLTK's punkt tokenizer
${PY_EVAL} -c "import nltk; nltk.download('punkt_tab', quiet=True)"

# Tulu 3 Persona IF + Conifer, decontaminated against IFEval and IFBench
[ -f ./datasets/calib/calib_ifchat.jsonl ] || python ours/data/build_calib.py --out_dir ./datasets/calib

# The BF16 model answers the same prompts (needs vLLM)
[ -f ./datasets/calib/calib_selfgen.jsonl ] || \
  ${PY_EVAL} ours/data/generate_selfgen.py --model "${MODEL}" --calib_dir ./datasets/calib

# Size of the candidate settings, for choosing UNIFORM_* in config.sh
python ours/size/bpw.py --model "${MODEL}" --w_groupsize ${TYPE_GS} --enumerate --budget ${BUDGET}
python ours/size/bpw.py --model "${MODEL}" --match ${BUDGET}
