#!/bin/bash
# Offline rehearsal of ours/colab/autorun.sh + remote_pipeline.sh with a fake `colab` CLI.
# Simulates: two failed GPU requests, a wrong GPU being handed out, the VM dying at step 03
# (fresh VM, resume from synced results), and a clean finish. Run: bash tests/test_colab_autorun.sh
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
T=$(mktemp -d)
FAKE_ROOT=${T}/vm/content
mkdir -p ${T}/bin ${T}/state "${FAKE_ROOT}"

# Throwaway git repo with the current working tree, for the fake VM to clone
git -C "${REPO}" ls-files -co --exclude-standard | grep -v '^third-party/' > ${T}/files
mkdir -p ${T}/src && (cd "${REPO}" && tar cf - -T ${T}/files) | (cd ${T}/src && tar xf -)
git -C ${T}/src init -q -b main && git -C ${T}/src add -A && git -C ${T}/src -c user.email=t@t -c user.name=t commit -qm test

cat > ${T}/bin/nvidia-smi <<'X'
#!/bin/bash
cat "${FAKE_STATE}/gpu_name"
X
cat > ${T}/bin/colab <<'X'
#!/bin/bash
# Fake Colab CLI: every `new` gives a brand-new empty VM under ${FAKE_ROOT}.
cmd=$1; shift
s=""; [ "${1:-}" = -s ] && { s=$2; shift 2; }
rewrite() { echo "$1" | sed "s#/content#${FAKE_ROOT}#g"; }
case ${cmd} in
  new)
    n=$(( $(cat ${FAKE_STATE}/new_calls 2>/dev/null || echo 0) + 1 )); echo $n > ${FAKE_STATE}/new_calls
    [ $n -le 2 ] && { echo "No GPU available" >&2; exit 1; }       # two shortages
    pkill -f "remote_pipeline.sh" 2>/dev/null; sleep 0.5             # old VM is gone
    rm -rf "${FAKE_ROOT}" && mkdir -p "${FAKE_ROOT}"
    if [ $n -eq 3 ]; then echo "Tesla T4" > ${FAKE_STATE}/gpu_name; else echo "NVIDIA A100-SXM4-40GB" > ${FAKE_STATE}/gpu_name; fi
    echo "$s" > ${FAKE_STATE}/live_session; echo "Allocated $s" ;;
  ssh)
    [ "$1" = -- ] && shift
    [ "$(cat ${FAKE_STATE}/live_session 2>/dev/null)" = "$s" ] || exit 255
    [ -f "${FAKE_ROOT}/.dead" ] && exit 255
    c=$(rewrite "$1"); c=${c//git clone -q --recursive/git clone -q}
    COLAB_ROOT="${FAKE_ROOT}" bash -c "$c" ;;
  upload) cp "$1" "$(rewrite "$2")" ;;
  download) [ -f "${FAKE_ROOT}/.dead" ] && exit 1; cp "$(rewrite "$1")" "$2" ;;
  stop) [ "$(cat ${FAKE_STATE}/live_session 2>/dev/null)" = "$s" ] && rm -f ${FAKE_STATE}/live_session; true ;;
  usage) echo "compute units: 123.4 left" ;;
  *) echo "fake colab: unsupported $cmd" >&2; exit 2 ;;
esac
X
chmod +x ${T}/bin/*

export PATH=${T}/bin:${PATH} FAKE_ROOT FAKE_STATE=${T}/state
cd ${T}/src
LOCAL_DIR=${T}/local GPUS="A100" RETRY_SECS=1 POLL_SECS=3 REPO_URL=${T}/src BRANCH=main \
PIPELINE_ENV="DRY_RUN=1 DRY_SLEEP=4 DRY_DIE_AT=03 DRY_DIE_FLAG=${T}/state/died_once" \
  bash ours/colab/autorun.sh > ${T}/out.txt 2>&1 || { cat ${T}/out.txt; echo "FAIL: autorun exited non-zero"; exit 1; }

cat ${T}/out.txt
check() { grep -q "$1" ${T}/out.txt || { echo "FAIL: expected '$1'"; exit 1; }; echo "ok: $2"; }
check "No GPU from"                      "retries while no GPU is available"
check "Asked for A100 but got Tesla T4"  "rejects a wrong GPU"
check "Session lost"                     "detects a dead VM"
check "Uploading previous results"       "resumes on a new VM from synced results"
check "Pipeline finished"                "finishes"
U=${T}/local/unpacked/G2PTQ/outputs/dryrun
for s in 00 01 02 03 04 05; do [ -f ${U}/step_${s}.txt ] || { echo "FAIL: missing step ${s} output"; exit 1; }; done
echo "ok: all six steps' outputs came back to the laptop"
grep -q "Step 01 already done" ${T}/local/run.log && echo "ok: finished steps were skipped after resuming" \
  || { echo "FAIL: steps were redone after resume"; exit 1; }
[ ! -f ${T}/state/live_session ] && echo "ok: VM released at the end" || { echo "FAIL: VM not released"; exit 1; }
rm -rf ${T}
echo "ALL PASSED"
