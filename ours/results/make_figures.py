"""Figures and results table for the project (ours/results/figures/).

Usage (from the repo root):
    python ours/results/make_figures.py ours/results/outputs ours/results/extra_bootstrap.json \
        ours/results/figures ours/results/rtn_bootstrap.json

The two JSON files come from ours/eval/poster_stats.py.
"""
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT, EXTRA, FIG = sys.argv[1], sys.argv[2], sys.argv[3]
RTN_BOOT = sys.argv[4] if len(sys.argv) > 4 else None
os.makedirs(FIG, exist_ok=True)

# Palette (validated: first three categorical slots pass all-pairs CVD in light mode)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 13, "axes.titlelocation": "left",
    "savefig.dpi": 300, "savefig.bbox": "tight", "font.family": "DejaVu Sans",
})

rows = {r["exp"]: r for r in csv.DictReader(open(os.path.join(OUT, "results.csv")))}
bf16 = json.load(open(os.path.join(OUT, "Qwen3.5-4B", "bf16", "ifeval", "summary.json")))
BF16 = 100 * bf16["prompt_level_strict_acc"]
extra = json.load(open(EXTRA))
search = json.load(open(os.path.join(OUT, "bit_search", "search_results.json")))

CAL = [("wikitext2", "wikitext2 (raw text)", BLUE, "o"),
       ("calib_ifchat", "Instruction-following chat", ORANGE, "s"),
       ("calib_selfgen", "Self-generated", AQUA, "D")]
CONFIGS = [("gptq_uniform", "GPTQ\nuniform"), ("gptq_typeaware", "GPTQ\ntype-aware"),
           ("g2ptq_uniform", "G²PTQ\nuniform"), ("g2ptq_typeaware", "G²PTQ\ntype-aware"),
           ("g2ptq_uniform_tw", "G²PTQ uniform\n+ token weights"),
           ("g2ptq_typeaware_tw", "G²PTQ type-aware\n+ token weights")]


def ifeval(exp):
    if exp in rows:
        return float(rows[exp]["ifeval_prompt_strict"])
    return 100 * json.load(open(os.path.join(OUT, "Qwen3.5-4B", exp, "ifeval", "summary.json")))["prompt_level_strict_acc"]


RTN = [("rtnclip_uniform", "RTN\nuniform"), ("rtnclip_typeaware", "RTN\ntype-aware")]   # same --w_clip as GPTQ/G2PTQ
RTN_MINMAX = ["rtn_uniform", "rtn_typeaware"]                                          # plain min-max scales
HAVE_RTN = all(os.path.exists(os.path.join(OUT, "Qwen3.5-4B", e, "ifeval", "summary.json"))
               for e in [x for x, _ in RTN] + RTN_MINMAX)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"))
    plt.close(fig)


# 1. Main result: IFEval per configuration and calibration set (dot plot; axis need not start at 0)
n_rtn = len(RTN) if HAVE_RTN else 0
fig, ax = plt.subplots(figsize=(10 + 1.4 * n_rtn, 4.8))
offsets = [-0.22, 0, 0.22]
for (cal, label, color, marker), off in zip(CAL, offsets):
    xs = [n_rtn + i + off for i in range(len(CONFIGS))]
    ys = [ifeval(f"{c}_{cal}") for c, _ in CONFIGS]
    ax.scatter(xs, ys, s=70, color=color, marker=marker, label=label, zorder=3,
               edgecolors="white", linewidths=1.5)
if n_rtn:
    ys = [ifeval(e) for e, _ in RTN]
    ax.scatter(range(n_rtn), ys, s=70, color=NEUTRAL, marker="^", label="None (RTN, clipped scales)", zorder=3,
               edgecolors="white", linewidths=1.5)
    for i, y in enumerate(ys):
        ax.text(i + 0.12, y, f"{y:.1f}", va="center", fontsize=9.5, color=INK2)
    ym = [ifeval(e) for e in RTN_MINMAX]
    ax.scatter(range(n_rtn), ym, s=60, facecolors="none", edgecolors=NEUTRAL, marker="^", linewidths=1.5,
               label="None (RTN, min-max scales)", zorder=3)
    for i, y in enumerate(ym):
        ax.text(i + 0.12, y, f"{y:.1f}", va="center", fontsize=9.5, color=INK2)
ax.axhline(BF16, color=INK2, linestyle=(0, (4, 3)), linewidth=1.5, zorder=2)
ax.text(n_rtn + len(CONFIGS) - 0.45, BF16 + 0.35, f"BF16 (unquantized) {BF16:.1f}%", ha="right", va="bottom",
        color=INK2, fontsize=10)
for i in range(1, n_rtn + len(CONFIGS)):
    ax.axvline(i - 0.5, color=INK2 if (n_rtn and i == n_rtn) else GRID, linewidth=1, zorder=1)
ax.set_xticks(range(n_rtn + len(CONFIGS)), [l for _, l in RTN[:n_rtn]] + [l for _, l in CONFIGS], fontsize=10)
ax.set_ylabel("IFEval prompt-level strict accuracy (%)")
ax.set_ylim(64 if n_rtn else 68, 84)
ax.yaxis.grid(True, color=GRID, linewidth=1)
ax.set_axisbelow(True)
ax.set_title("IFEval accuracy of Qwen3.5-4B at ~3.5 bits/weight")
ax.legend(title="Calibration data", frameon=False, loc="lower right", ncol=3, fontsize=10, title_fontsize=10)
save(fig, "fig1_ifeval_by_config")

# 2. Effects with 95% CIs (paired bootstrap, pooled over calibration sets)
tests = [
    ("Calibration: instruction chat vs wikitext2", "Calibration: IF chat vs wikitext2 (6 methods)"),
    ("Calibration: self-generated vs wikitext2", "Calibration: self-generated vs wikitext2 (6 methods)"),
    ("Both ideas (G²PTQ) vs GPTQ", "Both ideas vs GPTQ"),
    ("Idea 1 on GPTQ: type-aware vs uniform", "Idea 1 on GPTQ: type-aware vs uniform"),
    ("G²PTQ vs GPTQ (uniform bits)", "G2PTQ vs GPTQ (uniform bits)"),
    ("Idea 1 on G²PTQ: type-aware vs uniform", "Idea 1 on G2PTQ: type-aware vs uniform"),
    ("Both ideas vs plain G²PTQ", "Both ideas vs plain G2PTQ"),
    ("Idea 2: token weights (uniform bits)", "Idea 2 (uniform bits): token weights vs plain"),
    ("Idea 2: token weights (type-aware bits)", "Idea 2 (type-aware bits): token weights vs plain"),
]
fig, ax = plt.subplots(figsize=(9, 4.6))
for i, (label, key) in enumerate(tests):
    t = extra["tests"][key]
    y = len(tests) - 1 - i
    lo, hi = t["ci95"]
    sig = lo > 0
    color = BLUE if sig else NEUTRAL
    ax.plot([lo, hi], [y, y], color=color, linewidth=2.5, solid_capstyle="round", zorder=2)
    ax.scatter([t["diff_pp"]], [y], s=60, color=color, zorder=3, edgecolors="white", linewidths=1.5)
    ax.text(hi + 0.25, y, f"{t['diff_pp']:+.1f}  [{lo:+.1f}, {hi:+.1f}]", va="center", fontsize=9.5,
            color=INK if sig else INK2)
ax.axvline(0, color=INK2, linewidth=1)
ax.set_yticks(range(len(tests)), [l for l, _ in reversed(tests)], fontsize=10)
ax.set_xlabel("Difference in IFEval accuracy (percentage points), 95% CI")
ax.set_xlim(-3, 12.5)
ax.xaxis.grid(True, color=GRID, linewidth=1)
ax.set_axisbelow(True)
ax.set_title("Paired bootstrap over 541 prompts (blue: CI excludes 0)")
save(fig, "fig2_effects_forest")

# 3. Layer-type sensitivity: raw and per share of weights (two separate panels, one scale each)
# Parameter shares follow from the size calculator's numbers for the candidate maps:
#   all-3-bit 3.125 bpw; FFN-only-3 (DN4/At4/FF3) 3.4897; DN4/At3/FF3 3.407 -> attention share 8.3%.
cands = {tuple(c["bits"].values()): c["bpw"] for c in search["candidates"]}
bpw_443 = cands[(4, 4, 3)]
share_ffn = 4.125 - bpw_443
share_att = bpw_443 - cands[(4, 3, 3)]
share_dn = 1 - share_ffn - share_att
shares = {"deltanet": share_dn, "attention": share_att, "ffn": share_ffn}
names = {"deltanet": "Gated DeltaNet", "attention": "Full attention", "ffn": "FFN"}
kl = {t: search["sensitivity"][t]["metrics"]["KL-calib_heldout_if"] for t in names}
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
order = ["ffn", "deltanet", "attention"]
for ax, vals, title, fmt in [
    (axes[0], [kl[t] for t in order], "KL vs BF16 when only this type is 3-bit", "{:.3f}"),
    (axes[1], [kl[t] / (100 * shares[t]) * 100 for t in order], "KL per 1% of the model's weights (×100)",
     "{:.2f}"),
]:
    bars = ax.bar(range(3), vals, color=BLUE, width=0.55, zorder=2)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=10, color=INK)
    ax.set_xticks(range(3), [f"{names[t]}\n({100 * shares[t]:.0f}% of weights)" for t in order], fontsize=10)
    ax.set_title(title, fontsize=11.5)
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(vals) * 1.18)
fig.suptitle("Layer-type sensitivity (RTN, held-out instruction data)", x=0.01, ha="left", fontweight="bold",
             fontsize=13, y=1.04)
save(fig, "fig3_layer_sensitivity")

# 4. Bit allocation search: size vs damage
fig, ax = plt.subplots(figsize=(6.2, 4))
pts = sorted(search["candidates"], key=lambda c: c["bpw"])
xs = [c["bpw"] for c in pts]
ys = [c["metrics"]["KL-calib_heldout_if"] for c in pts]
ax.plot(xs, ys, color=BLUE, linewidth=2, zorder=2)
for c, x, y in zip(pts, xs, ys):
    best = c["bits"] == {"deltanet": 4, "attention": 4, "ffn": 3}
    ax.scatter([x], [y], s=90 if best else 60, color=ORANGE if best else BLUE, zorder=3,
               edgecolors="white", linewidths=1.5)
    b = c["bits"]
    ax.annotate(f"DeltaNet {b['deltanet']} / Attn {b['attention']} / FFN {b['ffn']}" + ("  (chosen)" if best else ""),
                (x, y), textcoords="offset points", xytext=(8, 4), fontsize=9.5,
                color=INK if best else INK2)
ax.set_xlabel("Average bits per quantized weight")
ax.set_ylabel("KL vs BF16 (held-out, RTN)")
ax.set_xlim(3.08, 3.75)
ax.set_ylim(0, max(ys) * 1.15)
ax.grid(True, color=GRID, linewidth=1)
ax.set_axisbelow(True)
ax.set_title("Bit-allocation search under a 3.5-bit budget")
save(fig, "fig4_bit_search")

# Results table (CSV + Markdown)
lines = ["| Configuration | " + " | ".join(l for _, l, _, _ in CAL) + " | Mean | vs BF16 (best set) |",
         "|---|" + "---|" * (len(CAL) + 2)]
table = []
for c, label in CONFIGS:
    vals = [ifeval(f"{c}_{cal}") for cal, *_ in CAL]
    mean = sum(vals) / len(vals)
    best_cal = max(CAL, key=lambda x: ifeval(f"{c}_{x[0]}"))[0]
    d = extra["vs_bf16"][f"{c}_{best_cal}"]
    lines.append(f"| {label.replace(chr(10), ' ')} | " + " | ".join(f"{v:.1f}" for v in vals) +
                 f" | {mean:.1f} | {d['diff_pp']:+.1f} [{d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f}] |")
    table.append([label.replace("\n", " ")] + [f"{v:.2f}" for v in vals] + [f"{mean:.2f}"])
if HAVE_RTN and RTN_BOOT:
    rb = json.load(open(RTN_BOOT))
    rtn_rows = [(RTN[0][0], "RTN uniform (clipped scales)", "RTN uniform vs BF16"),
                (RTN[1][0], "RTN type-aware (clipped scales)", "RTN type-aware vs BF16"),
                (RTN_MINMAX[0], "RTN uniform (min-max scales)", "RTN min-max uniform vs BF16"),
                (RTN_MINMAX[1], "RTN type-aware (min-max scales)", "RTN min-max type-aware vs BF16")]
    for e, label, key in rtn_rows:
        v, d = ifeval(e), rb[key]
        lines.append(f"| {label}, no calibration | {v:.1f} | {v:.1f} | {v:.1f} | {v:.1f} | "
                     f"{d['diff_pp']:+.1f} [{d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f}] |")
        table.append([label + ", no calibration"] + [f"{v:.2f}"] * 4)
lines.append(f"| BF16 (unquantized) | {BF16:.1f} | {BF16:.1f} | {BF16:.1f} | {BF16:.1f} | |")
open(os.path.join(FIG, "results_table.md"), "w").write("\n".join(lines) + "\n")
with open(os.path.join(FIG, "results_table.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["configuration"] + [l for _, l, _, _ in CAL] + ["mean"])
    w.writerows(table)
    w.writerow(["BF16 (unquantized)"] + [f"{BF16:.2f}"] * 4)
print("\n".join(lines))
print(f"shares: DeltaNet {share_dn:.3f}, attention {share_att:.3f}, FFN {share_ffn:.3f}")


# 5. Gain over the RTN floor (paired bootstrap; method rows pooled over the 3 calibration sets)
if HAVE_RTN and RTN_BOOT:
    rb = json.load(open(RTN_BOOT))
    tests5 = [
        ("G²PTQ type-aware (self-gen) vs RTN uniform", "G2PTQ type-aware selfgen vs RTN uniform"),
        ("G²PTQ type-aware vs RTN uniform", "G2PTQ type-aware vs RTN uniform"),
        ("G²PTQ type-aware vs RTN type-aware", "G2PTQ type-aware vs RTN type-aware"),
        ("GPTQ type-aware vs RTN type-aware", "GPTQ type-aware vs RTN type-aware"),
        ("G²PTQ uniform vs RTN uniform", "G2PTQ uniform vs RTN uniform"),
        ("GPTQ uniform vs RTN uniform", "GPTQ uniform vs RTN uniform"),
        ("GPTQ uniform, wikitext2 calibration only, vs RTN uniform", "GPTQ uniform wikitext2 vs RTN uniform"),
        ("RTN type-aware vs RTN uniform (Idea 1, no calibration)", "RTN type-aware vs RTN uniform"),
        ("RTN clipped vs min-max scales (uniform)", "RTN (clipped) vs RTN min-max, uniform"),
    ]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, (label, key) in enumerate(tests5):
        t = rb[key]
        y = len(tests5) - 1 - i
        lo, hi = t["ci95"]
        sig = lo > 0
        color = BLUE if sig else NEUTRAL
        ax.plot([lo, hi], [y, y], color=color, linewidth=2.5, solid_capstyle="round", zorder=2)
        ax.scatter([t["diff_pp"]], [y], s=60, color=color, zorder=3, edgecolors="white", linewidths=1.5)
        ax.text(hi + 0.3, y, f"{t['diff_pp']:+.1f}  [{lo:+.1f}, {hi:+.1f}]", va="center", fontsize=9.5,
                color=INK if sig else INK2)
    ax.axvline(0, color=INK2, linewidth=1)
    ax.set_yticks(range(len(tests5)), [l for l, _ in reversed(tests5)], fontsize=10)
    ax.set_xlabel("Gain in IFEval accuracy over RTN (percentage points), 95% CI")
    ax.set_xlim(-7, 15.5)
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.set_title("Gain over round-to-nearest (same size, same scale clipping; blue: CI excludes 0)", fontsize=12)
    save(fig, "fig5_gain_over_rtn")
