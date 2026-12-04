"""Paired-bootstrap statistics behind the poster and ours/results/figures.

Reads every model's IFEval per-prompt results (<outputs>/<model>/<exp>/ifeval/responses.jsonl) and writes:
    <out_dir>/extra_bootstrap.json   effects of calibration data, Idea 1, Idea 2, G2PTQ vs GPTQ; each model vs BF16
    <out_dir>/rtn_bootstrap.json     every method vs the RTN baselines (clipped and min-max scales)

Method: for each prompt, the difference B - A in prompt-level strict accuracy (+1, 0 or -1); with several pairs
(e.g. one per calibration set) the per-prompt differences are averaged across pairs first. The 541 prompts are
then resampled with replacement (10,000 times) and the 2.5th/97.5th percentiles of the mean form the 95% interval.
p_not_better = share of resamples with mean <= 0 (one-sided).

The committed JSON files are the ones the poster quotes. Rerunning reproduces them up to bootstrap resampling
noise in the interval ends (about +-0.05 points).

Usage:
    python ours/eval/poster_stats.py --outputs ours/results/outputs --out_dir ours/results
"""

import argparse
import json
import os

import numpy as np

CALIB = ["wikitext2", "calib_ifchat", "calib_selfgen"]
METHODS = ["gptq_uniform", "gptq_typeaware", "g2ptq_uniform", "g2ptq_typeaware", "g2ptq_uniform_tw",
           "g2ptq_typeaware_tw"]


class Stats:
    def __init__(self, root, n_boot, seed):
        self.root, self.n_boot = root, n_boot
        self.rng = np.random.default_rng(seed)
        self.cache = {}

    def load(self, exp):
        if exp not in self.cache:
            path = os.path.join(self.root, exp, "ifeval", "responses.jsonl")
            rows = [json.loads(l) for l in open(path) if l.strip()]
            self.cache[exp] = {r["key"]: float(r["prompt_strict"]) for r in rows}
        return self.cache[exp]

    def test(self, pairs):
        """pairs: [(A, B), ...] experiment names; returns the pooled B - A difference in percentage points."""
        loaded = [(self.load(a), self.load(b)) for a, b in pairs]
        keys = sorted(set.intersection(*[set(A) & set(B) for A, B in loaded]))
        per_prompt = np.array([np.mean([B[k] - A[k] for A, B in loaded]) for k in keys])
        idx = self.rng.integers(0, len(keys), (self.n_boot, len(keys)))
        means = per_prompt[idx].mean(axis=1)
        return {
            "diff_pp": 100 * float(per_prompt.mean()),
            "ci95": [100 * float(np.quantile(means, 0.025)), 100 * float(np.quantile(means, 0.975))],
            "p_not_better": float((means <= 0).mean()),
            "per_pair": [100 * float(np.mean([B[k] - A[k] for k in keys])) for A, B in loaded],
            "n_prompts": len(keys),
        }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", default="ours/results/outputs", help="Directory holding <model>/<exp>/ifeval/")
    ap.add_argument("--model", default="Qwen3.5-4B")
    ap.add_argument("--out_dir", default="ours/results")
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    s = Stats(os.path.join(a.outputs, a.model), a.n_boot, a.seed)

    # Effects of the design choices (Figure 3 of the poster, fig2 in ours/results/figures)
    tests = {}
    for cal, label in [("calib_ifchat", "IF chat"), ("calib_selfgen", "self-generated")]:
        tests[f"Calibration: {label} vs wikitext2 (6 methods)"] = s.test(
            [(f"{m}_wikitext2", f"{m}_{cal}") for m in METHODS])
    tests["Calibration: self-generated vs IF chat (6 methods)"] = s.test(
        [(f"{m}_calib_ifchat", f"{m}_calib_selfgen") for m in METHODS])
    pooled = lambda a_, b_: s.test([(f"{a_}_{c}", f"{b_}_{c}") for c in CALIB])  # noqa: E731
    tests["Idea 1 on GPTQ: type-aware vs uniform"] = pooled("gptq_uniform", "gptq_typeaware")
    tests["Idea 1 on G2PTQ: type-aware vs uniform"] = pooled("g2ptq_uniform", "g2ptq_typeaware")
    tests["Idea 2 (uniform bits): token weights vs plain"] = pooled("g2ptq_uniform", "g2ptq_uniform_tw")
    tests["Idea 2 (type-aware bits): token weights vs plain"] = pooled("g2ptq_typeaware", "g2ptq_typeaware_tw")
    tests["G2PTQ vs GPTQ (uniform bits)"] = pooled("gptq_uniform", "g2ptq_uniform")
    tests["G2PTQ vs GPTQ (type-aware bits)"] = pooled("gptq_typeaware", "g2ptq_typeaware")
    tests["Both ideas vs plain G2PTQ"] = pooled("g2ptq_uniform", "g2ptq_typeaware_tw")
    tests["Both ideas vs GPTQ"] = pooled("gptq_uniform", "g2ptq_typeaware_tw")
    vs_bf16 = {f"{m}_{c}": {k: v for k, v in s.test([("bf16", f"{m}_{c}")]).items() if k in ("diff_pp", "ci95")}
               for m in METHODS for c in CALIB}
    with open(os.path.join(a.out_dir, "extra_bootstrap.json"), "w") as f:
        json.dump({"tests": tests, "vs_bf16": vs_bf16}, f, indent=1)

    # Against round-to-nearest (no calibration data); "RTN" = clipped scales, as in the GPTQ/G2PTQ runs
    rtn = {}
    for prefix, lab in [("rtnclip", "RTN"), ("rtn", "RTN min-max")]:
        u, t = f"{prefix}_uniform", f"{prefix}_typeaware"
        rtn[f"{lab} type-aware vs {lab} uniform"] = s.test([(u, t)])
        rtn[f"GPTQ uniform vs {lab} uniform"] = s.test([(u, f"gptq_uniform_{c}") for c in CALIB])
        rtn[f"G2PTQ uniform vs {lab} uniform"] = s.test([(u, f"g2ptq_uniform_{c}") for c in CALIB])
        rtn[f"GPTQ type-aware vs {lab} type-aware"] = s.test([(t, f"gptq_typeaware_{c}") for c in CALIB])
        rtn[f"G2PTQ type-aware vs {lab} type-aware"] = s.test([(t, f"g2ptq_typeaware_{c}") for c in CALIB])
        rtn[f"G2PTQ type-aware vs {lab} uniform"] = s.test([(u, f"g2ptq_typeaware_{c}") for c in CALIB])
        rtn[f"GPTQ uniform wikitext2 vs {lab} uniform"] = s.test([(u, "gptq_uniform_wikitext2")])
        rtn[f"G2PTQ type-aware selfgen vs {lab} uniform"] = s.test([(u, "g2ptq_typeaware_calib_selfgen")])
        rtn[f"{lab} uniform vs BF16"] = s.test([("bf16", u)])
        rtn[f"{lab} type-aware vs BF16"] = s.test([("bf16", t)])
    rtn["RTN (clipped) vs RTN min-max, uniform"] = s.test([("rtn_uniform", "rtnclip_uniform")])
    rtn["RTN (clipped) vs RTN min-max, type-aware"] = s.test([("rtn_typeaware", "rtnclip_typeaware")])
    with open(os.path.join(a.out_dir, "rtn_bootstrap.json"), "w") as f:
        json.dump(rtn, f, indent=1)

    for name, d in list(tests.items()) + list(rtn.items()):
        lo, hi = d["ci95"]
        print(f"{name:52s} {d['diff_pp']:+6.2f}  [{lo:+.2f}, {hi:+.2f}]  p={d['p_not_better']:.4f}")


if __name__ == "__main__":
    main()
