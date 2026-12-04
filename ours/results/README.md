# Results

Everything behind the numbers in the top-level README and on the poster, for Qwen3.5-4B.

| Path | Contents |
|---|---|
| `outputs/results.csv` | One row per grid model: settings, bits per weight, size, held-out KL/PPL, IFEval, quantization time, peak memory |
| `outputs/Qwen3.5-4B/<run>/metrics.json` | Settings and KL/PPL for each quantization run |
| `outputs/Qwen3.5-4B/<run>/ifeval/summary.json` | IFEval accuracies for each model |
| `outputs/Qwen3.5-4B/<run>/ifeval/responses.jsonl` | Each of the 541 prompts: the model's answer and whether it passed (used for all statistics) |
| `outputs/Qwen3.5-4B/<run>/logs/` | Quantization logs |
| `outputs/bit_search/` | Layer-type sensitivity, every candidate bit map with its size and KL, and the chosen map |
| `outputs/bootstrap_*.json` | Paired bootstraps written by `scripts/ours/05_eval.sh` |
| `extra_bootstrap.json`, `rtn_bootstrap.json` | All effects with 95% intervals, from `ours/eval/poster_stats.py` |
| `figures/` | Figures and the full results table, from `make_figures.py` |

Run names: `<method>_<bits>[_tw]_<calibration>`, where method is `gptq` or `g2ptq`, bits is `uniform` (3-bit, group 32) or `typeaware` (DeltaNet 4 / attention 4 / FFN 3, group 128), `_tw` means token weights, and calibration is `wikitext2`, `calib_ifchat` or `calib_selfgen`. Other runs:

- `bf16`: the unquantized model.
- `rtnclip_*` / `rtn_*`: round-to-nearest without calibration, with clipped / min-max scales.
- `search_*`: bit-search candidates.
- `check_g2ptq`: the small check run (16 calibration sequences, 50 IFEval prompts).

The quantized checkpoints themselves are not included (about 9 GB each); `scripts/ours/` recreates them.

| Figure | Shows |
|---|---|
| `fig1_ifeval_by_config` | IFEval for every method and calibration set, with RTN and BF16 |
| `fig2_effects_forest` | Effects of calibration data, Idea 1, Idea 2 and G²PTQ vs GPTQ, with 95% intervals |
| `fig3_layer_sensitivity` | KL when only one layer type is rounded to 3 bits, raw and per share of weights |
| `fig4_bit_search` | Size vs KL for the candidate bit maps under the 3.5-bit budget |
| `fig5_gain_over_rtn` | Gain of each method over RTN at the same size |
