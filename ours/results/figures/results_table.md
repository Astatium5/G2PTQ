| Configuration | wikitext2 (raw text) | Instruction-following chat | Self-generated | Mean | vs BF16 (best set) |
|---|---|---|---|---|---|
| GPTQ uniform | 70.6 | 75.4 | 77.5 | 74.5 | -2.6 [-5.9, +0.6] |
| GPTQ type-aware | 71.2 | 81.0 | 79.1 | 77.1 | +0.9 [-2.2, +4.1] |
| G²PTQ uniform | 71.2 | 79.5 | 77.8 | 76.2 | -0.6 [-3.5, +2.4] |
| G²PTQ type-aware | 73.0 | 78.9 | 80.4 | 77.5 | +0.4 [-2.8, +3.5] |
| G²PTQ uniform + token weights | 73.9 | 78.4 | 77.5 | 76.6 | -1.7 [-4.6, +1.3] |
| G²PTQ type-aware + token weights | 72.6 | 78.6 | 79.7 | 77.0 | -0.4 [-3.5, +2.8] |
| RTN uniform (clipped scales), no calibration | 72.5 | 72.5 | 72.5 | 72.5 | -7.6 [-11.3, -3.9] |
| RTN type-aware (clipped scales), no calibration | 73.0 | 73.0 | 73.0 | 73.0 | -7.0 [-10.5, -3.3] |
| RTN uniform (min-max scales), no calibration | 66.2 | 66.2 | 66.2 | 66.2 | -13.9 [-17.7, -10.0] |
| RTN type-aware (min-max scales), no calibration | 66.9 | 66.9 | 66.9 | 66.9 | -13.1 [-17.4, -8.9] |
| BF16 (unquantized) | 80.0 | 80.0 | 80.0 | 80.0 | |
