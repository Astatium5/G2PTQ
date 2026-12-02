#!/bin/bash
# Run on YOUR LAPTOP and leave it running. Waits for a Colab GPU, runs the whole pipeline there,
# checks on it, keeps a copy of the results locally, and resumes on a new VM if the session is lost.
#
# One-time setup:
#   uv tool install google-colab-cli      # or: pip install google-colab-cli
#   colab sessions                        # first run opens a browser to sign in to Google
#   ls ~/.ssh/id_ed25519 || ssh-keygen -t ed25519   # colab ssh needs an SSH key
#
# Then, from the repo root:
#   bash ours/colab/autorun.sh                       # A100 or G4, all steps
#   GPUS="A100 G4 L4" SWEEP=1 bash ours/colab/autorun.sh
#   caffeinate -i bash ours/colab/autorun.sh         # macOS: keep the laptop awake
#
# Settings (environment variables):
#   GPUS="A100 G4"      accelerators to try, in order
#   STEPS=all           or e.g. "setup 00 01" for just the check run
#   SWEEP=0             1 = tune lambda/mode first (about 8 extra G2PTQ runs)
#   RETRY_MIN=5         minutes between allocation attempts
#   POLL_MIN=15         minutes between progress checks (and result syncs)
#   REPO_URL, BRANCH    what the VM clones (default: this repo's origin, main)
#   STOP_WHEN_DONE=1    release the VM when finished or failed (saves compute units)
#   HF_TOKEN            passed to the VM if set (optional)
set -uo pipefail

GPUS=${GPUS:-"A100 G4 L4"}
STEPS=${STEPS:-all}
SWEEP=${SWEEP:-0}
RETRY_MIN=${RETRY_MIN:-5}
POLL_MIN=${POLL_MIN:-15}
REPO_URL=${REPO_URL:-$(git config --get remote.origin.url 2>/dev/null || echo https://github.com/Astatium5/G2PTQ.git)}
BRANCH=${BRANCH:-main}
STOP_WHEN_DONE=${STOP_WHEN_DONE:-1}
LOCAL_DIR=${LOCAL_DIR:-./colab_results}
MAX_LOST_POLLS=3
RETRY_SECS=${RETRY_SECS:-$((RETRY_MIN * 60))}
POLL_SECS=${POLL_SECS:-$((POLL_MIN * 60))}
mkdir -p "${LOCAL_DIR}"
SESSION_FILE="${LOCAL_DIR}/session"

log() { echo "[$(date '+%F %T')] $*" | tee -a "${LOCAL_DIR}/autorun.log"; }
command -v colab >/dev/null || { echo "Install the Colab CLI first: uv tool install google-colab-cli"; exit 1; }
case "${REPO_URL}" in git@github.com:*) REPO_URL="https://github.com/${REPO_URL#git@github.com:}";; esac

with_timeout() {  # $1 = seconds, rest = command (macOS has no `timeout`)
  local secs=$1; shift
  "$@" & local pid=$!
  ( sleep "${secs}" && kill "${pid}" 2>/dev/null ) </dev/null >/dev/null 2>&1 & local watcher=$!  # must not hold the caller's pipes
  wait "${pid}"; local rc=$?
  kill "${watcher}" 2>/dev/null; wait "${watcher}" 2>/dev/null
  return ${rc}
}

remote() { with_timeout 300 colab ssh -s "${SESSION}" -- "$1"; }

gpu_pattern() {  # what nvidia-smi calls each accelerator
  case "$1" in
    A100) echo "A100" ;; H100) echo "H100" ;; L4) echo "L4" ;; T4) echo "T4" ;;
    G4) echo "RTX PRO 6000|Blackwell" ;; *) echo "$1" ;;
  esac
}

allocate() {
  local attempt=0
  while true; do
    for gpu in ${GPUS}; do
      attempt=$((attempt + 1))
      SESSION="g2ptq-$(date +%m%d-%H%M%S)"
      log "Requesting ${gpu} (attempt ${attempt})..."
      if with_timeout 900 colab new -s "${SESSION}" --gpu "${gpu}" >> "${LOCAL_DIR}/autorun.log" 2>&1 \
         && remote "nvidia-smi --query-gpu=name --format=csv,noheader" > "${LOCAL_DIR}/gpu.txt" 2>/dev/null; then
        if grep -qiE "$(gpu_pattern "${gpu}")" "${LOCAL_DIR}/gpu.txt"; then
          echo "${SESSION}" > "${SESSION_FILE}"
          log "Connected: session ${SESSION} on $(cat "${LOCAL_DIR}/gpu.txt")"
          return 0
        fi
        log "Asked for ${gpu} but got $(cat "${LOCAL_DIR}/gpu.txt"); releasing it"
      fi
      colab stop -s "${SESSION}" >/dev/null 2>&1 || true
    done
    log "No GPU from [${GPUS}] right now; retrying in $((RETRY_SECS / 60)) min"
    sleep "${RETRY_SECS}"
  done
}

start_pipeline() {
  log "Cloning ${REPO_URL} (${BRANCH}) on the VM"
  remote "test -d /content/G2PTQ || git clone -q --recursive -b ${BRANCH} ${REPO_URL} /content/G2PTQ" || return 1
  if [ -f "${LOCAL_DIR}/g2ptq_results.tgz" ]; then
    log "Uploading previous results to resume"
    with_timeout 1800 colab upload -s "${SESSION}" "${LOCAL_DIR}/g2ptq_results.tgz" /content/g2ptq_results.tgz || return 1
  fi
  local hf=""; [ -n "${HF_TOKEN:-}" ] && hf="HF_TOKEN=${HF_TOKEN}"
  remote "cd /content/G2PTQ && ${hf} SWEEP=${SWEEP} ${PIPELINE_ENV:-} nohup bash ours/colab/remote_pipeline.sh ${STEPS} \
    >> /content/g2ptq_run.log 2>&1 < /dev/null & echo started" || return 1
  log "Pipeline started (steps: ${STEPS}, sweep: ${SWEEP})"
}

sync_results() {
  remote "bash /content/G2PTQ/ours/colab/pack_results.sh" >/dev/null 2>&1 || return 1
  with_timeout 1800 colab download -s "${SESSION}" /content/g2ptq_results.tgz "${LOCAL_DIR}/g2ptq_results.tgz.part" \
    >/dev/null 2>&1 && mv "${LOCAL_DIR}/g2ptq_results.tgz.part" "${LOCAL_DIR}/g2ptq_results.tgz" || return 1
  with_timeout 600 colab download -s "${SESSION}" /content/g2ptq_run.log "${LOCAL_DIR}/run.log" >/dev/null 2>&1 || true
}

finish() {  # $1 = exit code
  sync_results && log "Results saved to ${LOCAL_DIR}/g2ptq_results.tgz (unpacked into ${LOCAL_DIR}/unpacked)"
  mkdir -p "${LOCAL_DIR}/unpacked" && tar xzf "${LOCAL_DIR}/g2ptq_results.tgz" -C "${LOCAL_DIR}/unpacked" 2>/dev/null
  [ "${STOP_WHEN_DONE}" = 1 ] && colab stop -s "${SESSION}" >/dev/null 2>&1 && log "VM released"
  colab usage 2>/dev/null | tee -a "${LOCAL_DIR}/autorun.log"
  exit "$1"
}

trap 'log "Interrupted. The VM keeps running; resume with: SESSION=${SESSION:-} bash ours/colab/autorun.sh"; exit 130' INT

if [ -n "${SESSION:-}" ]; then
  log "Re-attaching to session ${SESSION}"
else
  allocate
  until start_pipeline; do log "Could not start the pipeline; getting a new VM"; allocate; done
fi

lost=0
while true; do
  sleep "${POLL_SECS}"
  if out=$(remote "cat /content/g2ptq_state/status 2>/dev/null; tail -n 3 /content/g2ptq_run.log 2>/dev/null"); then
    lost=0
    st=$(echo "${out}" | head -n 1)
    log "${st} | $(echo "${out}" | tail -n 1 | cut -c1-160)"
    sync_results || log "(result sync failed; will retry)"
    case "${st}" in
      done) log "Pipeline finished."; finish 0 ;;
      failed:*) log "Pipeline failed at ${st#failed:}. Last log lines are in ${LOCAL_DIR}/run.log"; finish 1 ;;
    esac
  else
    lost=$((lost + 1))
    log "No answer from ${SESSION} (${lost}/${MAX_LOST_POLLS})"
    if [ ${lost} -ge ${MAX_LOST_POLLS} ]; then
      log "Session lost. Getting a new VM and resuming from the last synced results."
      colab stop -s "${SESSION}" >/dev/null 2>&1 || true
      allocate
      until start_pipeline; do allocate; done
      lost=0
    fi
  fi
done
