# Foreground weighting under the common six-site training schedule

We evaluated the effect of foreground weighting on TED and CauAug using the previous ResUNet32 training budget. The single change within each method was to set the foreground weight in supervised cross-entropy to eight throughout training. Background weight remained one. Both methods used SGD, batches of eight and the last checkpoint of each 150-epoch stage. Method-specific input transforms, distillation and per-slice normalization were retained.

## Development results

Both settings passed the locked validation rule on seeds 17 and 23. All 17 validation patients contributed.

| Method | Control | Weight 8 | Difference |
|---|---:|---:|---:|
| TED | 40.28 | 70.15 | +29.87 |
| CauAug | 54.39 | 62.28 | +7.89 |

## Test results

| Method | Standard CE | Weighted CE | Paired change [95% interval] | Positive seeds |
|---|---:|---:|---:|---:|
| TED | 37.68 ± 3.05 | 70.90 ± 0.78 | +33.23 [28.94, 38.03] | 5/5 |
| CauAug | 52.81 ± 3.23 | 65.83 ± 1.07 | +13.02 [9.59, 16.88] | 5/5 |

The table reports final foreground A-Dice in percent across five matched seeds. Changes are in percentage points. Each site has equal weight after averaging its patients. Intervals use paired bootstrap resampling of seeds and patients within sites, conditional on this site order. The same 31 test patients were used in earlier work.

| Method | A-Dice | BWTR | RMA | E-FWT |
|---|---:|---:|---:|---:|
| TED | 70.90 ± 0.78 | -1.67 ± 2.47 | 1.458 ± 0.035 | 23.28 ± 1.55 |
| CauAug | 65.83 ± 1.07 | -14.55 ± 2.34 | 1.539 ± 0.012 | 26.57 ± 1.78 |

## Acquisition and the last site transition

| Method | Weight | Acquisition | First five before | First five after | Change | Recall | FP / reference (%) | Volume ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TED | 1 | 53.99 | 56.96 | 34.91 | -22.05 | 28.85 | 5.43 | 0.34 |
| TED | 8 | 71.96 | 74.67 | 71.20 | -3.47 | 68.30 | 21.48 | 0.90 |
| CauAug | 1 | 67.98 | 65.25 | 49.82 | -15.43 | 41.61 | 6.01 | 0.48 |
| CauAug | 8 | 74.77 | 74.84 | 64.20 | -10.64 | 58.12 | 12.42 | 0.71 |

Acquisition averages the six site scores immediately after training on each corresponding site. The next columns track the first five sites before and after learning the sixth. Recall, false positive volume relative to the reference and predicted volume relative to the reference describe final predictions across all six sites. Weighting changed both initial learning and subsequent retention. The two methods differ in their underlying transformations and distillation objectives.

See [reproduction details](REPRODUCTION.md), [the frozen decision](state/locked.json), [per-seed test results](results/seeds.csv), [site trajectories](results/sites.csv) and [paired differences](results/paired.csv).

The [mask sensitivity summary](results/masks.json) uses the same final predictions. The authorized script [sensitivity.py](sensitivity.py) verifies the original case counts and calculates foreground Dice, the foreground and background average, and the change with the alternative label threshold.
