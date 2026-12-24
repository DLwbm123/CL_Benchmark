# Six-site prostate MRI segmentation under the shared training schedule

TED and CauAug use the same ResUNet32, six sites, patient splits, 150 epochs per site, SGD, batch size eight and cross-entropy supervision. Each trajectory has 42,750 updates. Both methods carry the last checkpoint of each site to the next. At inference each uses batch normalization statistics from the current slice. The development comparison retained the standard learning rate at all sites.

| Method | A-Dice (%) | BWTR (%) | RMA | E-FWT (points) | Dice at acquisition (%) |
|---|---:|---:|---:|---:|---:|
| TED | 37.68 ± 3.05 | −39.30 ± 8.00 | 0.916 ± 0.089 | 10.02 ± 1.65 | 53.99 ± 2.42 |
| CauAug | 52.81 ± 3.23 | −27.39 ± 5.33 | 1.340 ± 0.014 | 15.75 ± 0.81 | 67.98 ± 0.95 |

All entries give means and sample standard deviations for seeds 1–5. We first averaged volumetric foreground Dice over test patients within sites and then weighted the six sites equally. The test set comprises 31 patients. With matched seeds and patients, the mean A-Dice difference between CauAug and TED was 15.13 points (95% paired bootstrap interval 9.72 to 20.87). The interval resamples both seeds and patients within sites.

Mean Dice on the first five sites declined from 56.96% to 34.91% for TED and from 65.25% to 49.82% for CauAug after training at the sixth site. The change was negative for both methods in every seed. The corresponding mean foreground recall fell from 46.22% to 26.28% and from 54.50% to 37.53%. The decline applies to this specific task order.

## Records

- [Reproduction and data requirements](REPRODUCTION.md)
- [Development results](results/development.csv) and [selected configuration](state/locked.json)
- [Five-seed results](results/seed.csv) and [means and standard deviations](results/summary.csv)
- [Acquisition and final scores by site](results/stage.csv) and [old-site changes](results/transitions.csv)
- [Paired comparison and mask sensitivity](results/tables.json)
- [Aggregate foreground performance before and after site six](results/retention.csv)

The [earlier controlled comparison](../controlled_comparisons_20261220) and the [50-epoch medical schedule](../medical_schedule_20261221) remain available. The latter changed the optimizer, schedule, loss, batch size and checkpoint rule together. Its comparison with this run cannot identify the contribution of a single training choice.
