"""Make the two manual decisions automatically, for unattended runs.

    python ours/colab/auto_config.py uniform   # size-match the uniform baseline to the type-aware map
    python ours/colab/auto_config.py tw        # pick lambda / mode with the lowest held-out KL from the sweep

Both edit scripts/ours/config.sh in place and print what they chose.
"""
import glob
import json
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "ours", "size"))
sys.path.insert(0, REPO)
CONFIG = os.path.join(REPO, "scripts", "ours", "config.sh")


def cfg_get(key):
    out = subprocess.run(["bash", "-c", f"source {CONFIG} >/dev/null 2>&1; echo ${{{key}}}"],
                         capture_output=True, text=True, cwd=REPO, check=True).stdout.strip()
    return out


def cfg_set(**values):
    text = open(CONFIG).read()
    for key, val in values.items():
        text, n = re.subn(rf"^{key}=.*$", f"{key}={val}", text, flags=re.M)
        if n != 1:
            raise SystemExit(f"{key} not found in {CONFIG}")
    open(CONFIG, "w").write(text)
    print("config.sh: " + ", ".join(f"{k}={v}" for k, v in values.items()))


def pick_uniform():
    from bpw import read_headers, size_report, make_args
    model, type_map, type_gs = cfg_get("MODEL"), cfg_get("TYPE_MAP"), int(cfg_get("TYPE_GS"))
    if not os.path.isfile(os.path.join(REPO, type_map)) and not os.path.isfile(type_map):
        raise SystemExit(f"{type_map} not found: run 02_bit_search.sh first")
    headers = read_headers(os.path.join(REPO, model) if not os.path.isabs(model) else model)
    target = size_report(headers, make_args(4, type_gs, os.path.join(REPO, type_map)))["avg_bpw_quantized"]
    best = None
    for bits in (2, 3, 4):
        for gs in (-1, 256, 128, 64, 32, 16):
            bpw = size_report(headers, make_args(bits, gs, None))["avg_bpw_quantized"]
            key = (round(abs(bpw - target), 6), -bpw)  # closest; ties go to the larger (more generous) baseline
            if best is None or key < best[0]:
                best = (key, bits, gs, bpw)
    _, bits, gs, bpw = best
    print(f"Type-aware map: {target:.3f} bpw -> uniform {bits}-bit, groupsize {gs}: {bpw:.3f} bpw")
    cfg_set(UNIFORM_BITS=bits, UNIFORM_GS=gs)


def pick_tw():
    out, model_name = cfg_get("OUT"), os.path.basename(cfg_get("MODEL").rstrip("/"))
    rows = []
    for path in glob.glob(os.path.join(REPO, out, model_name, "sweep_tw_*", "metrics.json")):
        m = re.search(r"sweep_tw_(source|prediction)_lam([0-9.]+)", path)
        kl = json.load(open(path))["metrics"].get("KL-calib_heldout_if")
        if m and kl is not None:
            rows.append((kl, m.group(1), m.group(2)))
    if not rows:
        print("No sweep results: keeping LAMBDA / TW_MODE from config.sh")
        return
    rows.sort()
    for kl, mode, lam in rows:
        print(f"  {mode:<10} lambda={lam:<4} held-out KL {kl:.5f}")
    kl, mode, lam = rows[0]
    cfg_set(LAMBDA=lam, TW_MODE=mode)


if __name__ == "__main__":
    {"uniform": pick_uniform, "tw": pick_tw}[sys.argv[1]]()
