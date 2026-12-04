# Layer-Type-Aware Quantization and Token-Weighted G²PTQ on Qwen3.5-4B

**Sungboo Park and Dima Golubenko**, CSCI 5942 AI Engineering, University of Colorado Boulder, Fall 2026.

This repository is our fork of [G²PTQ](https://github.com/G2PTQ/G2PTQ) (Liu et al., [arXiv:2609.31009](https://arxiv.org/abs/2609.31009)). We added two ideas on top of it, a full experimental pipeline and an instruction-following evaluation, and ran them on Qwen3.5-4B. The original G²PTQ README is kept as [`README_G2PTQ.md`](README_G2PTQ.md).

## Summary

We compressed Qwen3.5-4B from 16 to about 3.5 bits per weight (8.41 GB → 2.84 GB, 66% smaller) and measured whether it still follows instructions, using IFEval (541 prompts, prompt-level strict accuracy).

- **Calibration data mattered most.** Quantizing with instruction-style text instead of WikiText-2 added **+6.5 points** (95% CI +4.7 to +8.4), consistently across all six method settings. The best models (80.4% and 81.0%) are statistically indistinguishable from the unquantized model (80.0%). Calibrated on WikiText-2, GPTQ was no better than plain rounding.
- **Idea 1, layer-type-aware bits** (4 bits for DeltaNet and attention, 3 for FFN, same total size): **+2.6 points** for GPTQ (significant), +1.3 for G²PTQ (not significant).
- **Idea 2, token-weighted G²PTQ:** no measurable effect (−0.49 and +0.43 points; both intervals include zero).
- **G²PTQ vs GPTQ:** +0.37 points with type-aware bits (not significant), at 2.6× the quantization time and 5.4× the peak GPU memory.
- **Against round-to-nearest (RTN)** at the same size and scale clipping, calibrated G²PTQ gains +4.4 to +7.9 points.

These are exploratory results: one model, one seed, one benchmark.

## What we did

### Problem

Post-training quantization (PTQ) shrinks a trained model by storing its weights in a few bits, without retraining. Methods are usually judged on perplexity, but what users need from a chat model is that it still follows instructions. We asked how to keep instruction following at a fixed size of about 3.5 bits per weight, and tested two ideas for doing so on top of GPTQ ([Frantar et al., 2023](https://arxiv.org/abs/2210.17323)) and G²PTQ.

### Model

[Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) is a hybrid model: of its 32 layers, 24 mix tokens with **Gated DeltaNet** (a fixed-size linear-attention memory) and 8 with **full attention**, in a repeating 3:1 pattern; every layer also has a feed-forward network (**FFN**). The three layer types do different kinds of computation, so they may tolerate rounding differently.

### Idea 1: layer-type-aware bit allocation

`--w_bits_map` gives each layer type its own bit width and group size. `ours/search/bit_search.py` chooses them:

1. **Sensitivity:** round one layer type at a time to 3 bits (RTN) and measure KL divergence from the original model on held-out instruction data. FFN 0.155, DeltaNet 0.118, attention 0.066; per weight, attention is about 3× and DeltaNet about 1.7× as sensitive as FFN.
2. **Budgeted search:** enumerate 3 or 4 bits per type (group size 128), keep the combinations at or under 3.5 bits per weight, rank them by held-out KL, and confirm the top two with GPTQ.

The winner, **DeltaNet 4 / attention 4 / FFN 3 bits** (3.49 bits per weight including scales), is compared with **uniform 3-bit, group size 32** (3.50 bits per weight), so both settings have the same size.

### Idea 2: token-weighted G²PTQ

Inspired by RSQ ([Sung et al., 2025](https://arxiv.org/abs/2503.01820)), each calibration token t gets a weight wₜ (mean 1) from two signals measured on the original model: attention received in the full-attention layers, and DeltaNet retention (write strength β times the memory decay over the next 64 tokens). The signals are combined as robust z-scores (λ = 1), passed through exp(0.5·s) and clipped to [0.2, 5]. The weights scale each token's contribution to G²PTQ's curvature estimate (H ≈ Σ wₜFₜ) and to its block loss gradient (g = ∇ Σ wₜℓₜ). `ours/token_weights/compute_token_weights.py` computes them; `gptq_utils/token_weights.py` applies them.

### Calibration data

Three sets of 128 sequences × 2,048 tokens each:

| Set | Contents |
|---|---|
| `wikitext2` | WikiText-2 training text, the usual choice in quantization papers |
| `calib_ifchat` | 3,003 Tulu 3 Persona IF + 997 Conifer conversations: prompts with verifiable constraints and their answers |
| `calib_selfgen` | 1,500 prompts from the same pool, answered by the unquantized Qwen3.5-4B itself |

The instruction pool was decontaminated against IFEval and IFBench (no shared 8-word sequence). Conversations are rendered with Qwen's chat template (thinking off) and packed at conversation boundaries. A separate set of 400 held-out conversations measures KL and perplexity and drives the bit search.

### Grid, baselines and evaluation

- **Grid:** 6 settings × 3 calibration sets = 18 models: GPTQ and G²PTQ, each with uniform and type-aware bits, plus G²PTQ with token weights for both bit settings. All use scale clipping (`--w_clip`).
- **Baselines:** the unquantized BF16 model, and RTN at both bit settings with no calibration data, with clipped scales (the like-for-like baseline) and with plain min-max scales.
- **Evaluation:** IFEval with vLLM, thinking off, greedy decoding, up to 1,280 tokens, on a dequantized 16-bit copy of each quantized model (identical weights, so identical accuracy).
- **Statistics:** 95% paired-bootstrap intervals over the 541 prompts (10,000 resamples), pooled across calibration sets or methods where stated.
- **Compute:** one NVIDIA A100 80GB on CU Boulder's Alpine cluster; the RTN baselines on a rented A100 40GB.

## Results

IFEval prompt-level strict accuracy (%). The full table with intervals is [`ours/results/figures/results_table.md`](ours/results/figures/results_table.md).

| Configuration | WikiText-2 | Instruction chat | Self-generated | Mean |
|---|---|---|---|---|
| GPTQ, uniform | 70.6 | 75.4 | 77.5 | 74.5 |
| GPTQ, type-aware | 71.2 | **81.0** | 79.1 | 77.1 |
| G²PTQ, uniform | 71.2 | 79.5 | 77.8 | 76.2 |
| G²PTQ, type-aware | 73.0 | 78.9 | **80.4** | **77.5** |
| G²PTQ, uniform + token weights | 73.9 | 78.4 | 77.5 | 76.6 |
| G²PTQ, type-aware + token weights | 72.6 | 78.6 | 79.7 | 77.0 |
| RTN, uniform (clipped / min-max scales), no calibration | | | | 72.5 / 66.2 |
| RTN, type-aware (clipped / min-max scales), no calibration | | | | 73.0 / 66.9 |
| BF16 (unquantized) | | | | 80.0 |

![IFEval by configuration](ours/results/figures/fig1_ifeval_by_config.png)

Key effects (difference in points, 95% CI):

| Comparison | Difference |
|---|---|
| Instruction chat vs WikiText-2 calibration (6 methods) | +6.53 [+4.74, +8.35] |
| Self-generated vs WikiText-2 calibration (6 methods) | +6.56 [+4.59, +8.53] |
| Idea 1, GPTQ: type-aware vs uniform | +2.59 [+0.55, +4.68] |
| Idea 1, G²PTQ: type-aware vs uniform | +1.29 [−0.74, +3.33] |
| Idea 2, type-aware bits: token weights vs none | −0.49 [−2.34, +1.42] |
| Idea 2, uniform bits: token weights vs none | +0.43 [−1.48, +2.34] |
| G²PTQ vs GPTQ, type-aware bits | +0.37 [−1.60, +2.34] |
| G²PTQ type-aware vs RTN type-aware (clipped) | +4.44 [+1.17, +7.76] |
| GPTQ uniform, WikiText-2 only, vs RTN uniform (clipped) | −1.85 [−5.91, +2.22] |

![Effects](ours/results/figures/fig2_effects_forest.png)

| | Quantization time | Peak GPU memory | Size |
|---|---|---|---|
| GPTQ, uniform / type-aware | 1.07 h / 0.34 h | 3.5 GB / 2.9 GB | 2.84 GB |
| G²PTQ, uniform / type-aware | 1.31 h / 0.89 h | 16.1 GB / 15.5 GB | 2.84 GB |
| BF16 | | | 8.41 GB |

Times are averaged over the three calibration sets. Sizes are the text model computed from bit accounting (`ours/size/bpw.py`); we evaluated dequantized copies and did not build packed low-bit files.

More figures in [`ours/results/figures/`](ours/results/figures/): layer-type sensitivity, the bit-allocation search, and the gain of each method over RTN.

## Repository layout

Everything we added is under `ours/`, `scripts/ours/` and `tests/`, plus small patches to the upstream code. Upstream behavior is unchanged unless one of the new options is passed.

| Path | What it is |
|---|---|
| `gptq_utils/bits_map.py` | `--w_bits_map`: per-layer-type bit width and group size |
| `gptq_utils/token_weights.py` | Loads token weights (checked against the calibration tokens' hash) and applies them per batch |
| `gptq_utils/g2ptq_utils.py`, `gptq_utils/gptq_utils.py`, `gptq_utils/main.py` | Patched for per-module bit settings and token weights |
| `ptq.py`, `process_args.py` | `--save_dequant_model` (16-bit copy of the quantized model for vLLM), `metrics.json`, the new options |
| `utils/datasets/calib_chat.py` | The chat calibration sets, packed at conversation boundaries |
| `ours/data/` | Building the instruction calibration pool (with decontamination) and the self-generated set |
| `ours/token_weights/` | Computing token weights (Idea 2) |
| `ours/size/bpw.py` | Bits per weight and model size from the checkpoint's tensor shapes |
| `ours/search/bit_search.py` | Sensitivity analysis and budgeted bit search (Idea 1) |
| `ours/eval/` | IFEval with vLLM, paired bootstrap, results table, the poster's statistics |
| `ours/results/` | All results: per-model metrics and per-prompt IFEval outputs, statistics, figures |
| `scripts/ours/` | The pipeline, steps 00–06, environment setup and the Slurm job we used |
| `tests/` | CPU tests for the new code |
| [`ours/README.md`](ours/README.md) | Detailed guide: every step, options, tests, known limits |

## Reproducing

**Without a GPU:** every number and figure can be regenerated from the committed per-prompt outputs.

```bash
pip install numpy matplotlib
python ours/eval/poster_stats.py --outputs ours/results/outputs --out_dir /tmp/stats   # all confidence intervals
python ours/results/make_figures.py ours/results/outputs ours/results/extra_bootstrap.json /tmp/figures ours/results/rtn_bootstrap.json
```

Recomputed intervals match the committed ones (the numbers we reported) up to bootstrap resampling noise of a few hundredths of a point.

**Full pipeline:** one NVIDIA GPU with at least 40 GB (we used an A100 80GB), a CUDA 12.x or 13.x toolkit, and about a day of GPU time.

```bash
git clone --recursive https://github.com/Astatium5/G2PTQ.git && cd G2PTQ
bash scripts/ours/setup_env.sh                       # quantization + vLLM environments in ./.venvs
source .venvs/venv-quant/bin/activate && export PY_EVAL=$PWD/.venvs/venv-eval/bin/python

bash scripts/ours/00_prepare.sh       # download the model and data, build calibration sets (~30 min)
bash scripts/ours/01_check_run.sh     # small end-to-end check
bash scripts/ours/02_bit_search.sh    # Idea 1: sensitivity + bit search
bash scripts/ours/03_token_weights.sh # Idea 2: token weights
EVAL_AFTER=1 DELETE_DEQUANT=1 bash scripts/ours/04_grid.sh   # the 18 models, each evaluated on IFEval
bash scripts/ours/05_eval.sh          # BF16 IFEval, results.csv, bootstraps
bash scripts/ours/06_rtn.sh           # RTN baselines
```

On a Slurm cluster, [`scripts/ours/alpine.sbatch`](scripts/ours/alpine.sbatch) runs all of the above as one job (the exact setup we used on Alpine). Settings live in `scripts/ours/config.sh`. CPU tests: see [`ours/README.md`](ours/README.md#tests-cpu-no-gpu-needed).

## Limitations

- One model, one random seed, one benchmark (IFEval). Confidence intervals cover prompt sampling only, not seed or calibration-sample variation.
- The two bit settings differ in group size (128 vs 32); we matched total size, so Idea 1 changes bit allocation and group size together.
- Held-out KL both selected the bit map and improved with it, so the KL gain is partly built in; IFEval is the independent test.
- Sizes are computed, not measured, and speed was not measured: we evaluated dequantized copies, and no fast kernel exists for mixed 3/4-bit weights.
- Token weights were tested with one setting (λ = 1, τ = 0.5); the two signals were not ablated separately.

## References

1. E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh. GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. [arXiv:2210.17323](https://arxiv.org/abs/2210.17323), 2023.
2. R. Liu et al. G²PTQ: Improving LLM Post-Training Quantization with Generalized Gradient Compensation. [arXiv:2609.31009](https://arxiv.org/abs/2609.31009), 2026.
3. Y.-L. Sung et al. RSQ: Learning from Important Tokens Leads to Better Quantized LLMs. [arXiv:2503.01820](https://arxiv.org/abs/2503.01820), 2025.
4. J. Zhou et al. Instruction-Following Evaluation for Large Language Models (IFEval). [arXiv:2311.07911](https://arxiv.org/abs/2311.07911), 2023.

## Acknowledgments and license

Built on the [G²PTQ](https://github.com/G2PTQ/G2PTQ) code base (MIT license, see [`LICENSE`](LICENSE)). Experiments used CU Boulder Research Computing's Alpine cluster.
