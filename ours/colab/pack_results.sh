#!/bin/bash
# Runs ON the Colab VM: pack everything needed to resume (and to write the report) into
# /content/g2ptq_results.tgz. Leaves out model checkpoints and caches that are cheap to rebuild.
set -euo pipefail
COLAB_ROOT=${COLAB_ROOT:-/content}
cd ${COLAB_ROOT}
items=()
for p in G2PTQ/outputs G2PTQ/cache/token_weights G2PTQ/cache/tokens G2PTQ/datasets/calib \
         G2PTQ/scripts/ours/config.sh g2ptq_state g2ptq_run.log; do
  [ -e "${p}" ] && items+=("${p}")
done
tar czf g2ptq_results.tgz.tmp --exclude='dequant_model' --exclude='export_model' \
  --exclude='g2ptq_state/setup_done' --exclude='g2ptq_state/restored' "${items[@]}"
mv g2ptq_results.tgz.tmp g2ptq_results.tgz
du -h g2ptq_results.tgz | cut -f1
