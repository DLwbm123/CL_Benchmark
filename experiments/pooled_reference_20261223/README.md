# Pooled training across six prostate MRI sites

Training one ResUNet32 mid model per seed on all six sites from the first epoch yielded **71.92 ± 0.54** foreground A-Dice on 31 held-out patients. This is the prespecified epoch-150 endpoint. The mean was 5.43 percentage points higher than the earlier cumulative training reference. The five same-numbered seed differences had a median of 2.40 points. Seed 5 showed the largest change, from 52.38 to 72.30.

| Training and evaluation | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Mean ± sample SD |
|---|---:|---:|---:|---:|---:|---:|
| Earlier cumulative reference | 70.93 | 68.96 | 70.03 | 70.10 | 52.38 | 66.48 ± 7.91 |
| All sites pooled, epoch 150 | 71.37 | 72.18 | 72.43 | 71.29 | 72.30 | 71.92 ± 0.54 |
| All sites pooled, validation selection | 71.51 | 73.10 | 71.98 | 71.59 | 73.02 | 72.24 ± 0.77 |
| Epoch selected on validation | 45 | 135 | 110 | 143 | 144 | — |

The training set contained 68 patients and 2,266 slices. We used cross-entropy and SGD, with batches of eight, including the smaller final batch. We halved the initial learning rate of 0.008 after epoch 80. Each run used 42,600 updates in 150 epochs. The secondary endpoint uses the earliest maximum validation A-Dice over 17 patients in the same run. All ten endpoints were fixed before test evaluation. Validation selection changed the test mean by +0.33 percentage points. Four seeds improved and one declined.

We computed foreground Dice per patient over the entire volume, averaged the patients at each site and gave the six sites equal weight. Each site's mean for the final epoch exceeded the earlier reference. The two training protocols differ in how sites become available and in their total update counts. This comparison alone cannot identify why the earlier fifth seed was low.

The earlier 50-epoch TED and CauAug runs averaged 69.99 and 72.38, respectively. The corresponding differences from the pooled final epoch are −1.92 and +0.46 percentage points before rounding. Those runs differ in optimization, inference normalization and model selection. The pooled reference measures performance with all training sites available together.

- [Reproduction instructions](REPRODUCTION.md) and [configuration](config.json)
- [Summary](results/summary.csv), [per-seed results](results/by_seed.csv) and [site-level results](results/by_site.csv)
- [Changes across protocols](results/changes.csv) and [descriptive method comparisons](results/comparison.csv)
- [Learning curves](results/learning.csv) and [verification summary](results/execution.json)
