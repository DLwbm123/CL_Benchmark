# Six-site foreground Dice with a common ResUNet backbone

We evaluated TED and CauAug across six prostate MRI sites with a 50-epoch Adam schedule. For each method, validation on development seed 17 determined the settings before training seeds 1–5. The test set contained 31 patients. Foreground Dice was computed for each 3D volume and averaged within sites, then across sites. Values are means ± sample standard deviations across five seeds.

| Method | Final A-Dice (%) | Acquisition (%) | BWTR (%) | RMA | E-FWT (pp) |
|---|---:|---:|---:|---:|---:|
| TED | 69.99 ± 1.42 | 77.55 ± 0.64 | −12.10 ± 2.72 | 1.084 ± 0.028 | 27.81 ± 1.28 |
| CauAug | 72.38 ± 0.83 | 79.89 ± 0.26 | −11.52 ± 1.46 | 1.127 ± 0.018 | 33.93 ± 1.29 |

The preceding U-Net runs averaged 71.85 ± 5.74 for TED and 78.73 ± 3.21 for CauAug. Their means exceeded the corresponding ResUNet means by 1.86 and 6.35 percentage points. U-Net seeds were 41, 43, 47, 53 and 59. These are descriptive comparisons across training configurations. Differences in seeds, optimization and model selection limit attribution to backbone choice.

Both methods used batch size four, an initial learning rate of 0.0002 at the first site and 0.00002 thereafter, with a multiplier of 0.99 each epoch. The distillation weights were 0.01 for TED and 0.001 for CauAug. The first validation case of each site selected the checkpoint. The remaining 11 validation cases were held out for development. Inference used per-slice batch normalization with no persistent updates. RMA uses 25 independent ResUNet models trained separately on sites 2–6 across five seeds.

The private audit recomputed the scores of each patient at initialization and the six training stages, as well as all independent references. The public tables can be reproduced using site-level averages alone.

- [Reproduction and definitions](REPRODUCTION.md)
- [Development comparisons](results/development.csv) and [selected configurations](results/choices.json)
- [Five-seed results](results/by_seed.csv), [per-site means](results/by_site.csv) and [comparisons with other schedules](results/comparison.csv)
- [Training summaries](results/training_summary.csv) and [execution record](results/execution.json)
