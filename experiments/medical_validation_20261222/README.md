# Comparing six-site ResUNet training schedules

The two validation-selected short schedules yielded final foreground A-Dice of **73.46 ± 2.98 for TED** and **74.50 ± 1.52 for CauAug**. Scores use 31 test patients and five training seeds. We computed 3D foreground Dice for each patient, averaged within each site and then gave all six sites equal weight. Standard deviations use the sample denominator.

| Method | U-Net | ResUNet, 50 epochs per site | ResUNet, short schedule | Short minus U-Net (pp) |
|---|---:|---:|---:|---:|
| TED | 71.85 ± 5.74 | 69.99 ± 1.42 | 73.46 ± 2.98 | +1.61 |
| CauAug | 78.73 ± 3.21 | 72.38 ± 0.83 | 74.50 ± 1.52 | −4.22 |

The U-Net and ResUNet cohorts used different seeds. Differences of means were computed before rounding. Cross-backbone contrasts include differences in training and do not isolate the effect of architecture.

| Short schedule | Acquisition (%) | BWTR (%) | RMA | E-FWT (pp) |
|---|---:|---:|---:|---:|
| TED | 77.82 ± 1.70 | −6.38 ± 2.52 | 1.090 ± 0.035 | 33.38 ± 2.75 |
| CauAug | 79.18 ± 0.80 | −6.91 ± 1.46 | 1.115 ± 0.018 | 37.79 ± 3.08 |

The ResUNet comparisons used identical seeds, first-stage weights and reference models. Relative to 50 epochs per site, mean final A-Dice increased by 3.46 points for TED and 2.13 points for CauAug. Four of five seeds improved for each method. Mean performance on the first five sites increased in all five seeds, by 4.61 points for TED and 3.39 points for CauAug on average. Final-site Dice decreased by 2.28 and 4.18 points, respectively. Both short schedules had greater variation across seeds.

## Validation and training

The six prostate MRI sites, checkpoint rule and original first-site weights were kept fixed. The full schedule used 50 epochs at each site. The short schedule kept 50 epochs at site 1, then used 8 epochs per site, with a foreground weight of 8 in the cross-entropy term and random affine transformations during training. Both schemes used Adam, batch size 4, a starting rate of 0.0002 at site 1 and 0.00002 thereafter, with a multiplier of 0.99 per epoch. Distillation remained at 0.01 for TED. CauAug used 0.001 in the full schedule and 0.004 in the selected short schedule. Both used per-slice BN at inference.

| Method | Schedule | Development seed 17 | Development seed 23 | Mean |
|---|---|---:|---:|---:|
| TED | 50 epochs | 62.81 | 68.40 | 65.61 |
| TED | Short G | 71.45 | 65.57 | 68.51 |
| CauAug | 50 epochs | 59.92 | 67.68 | 63.80 |
| CauAug | Short G | 66.80 | 68.91 | 67.86 |
| CauAug | Short I | 65.86 | 70.40 | 68.13 |

The first validation case at each site determined the checkpoint for that stage. We used the remaining 11 validation cases for schedule selection. The screen on development seed 17 included four candidates for TED and eight for CauAug. Each had to preserve acquisition and improve final performance by at least one point. The highest final score and the best acquisition among candidates less than one point from that score defined the shortlist. On seed 23 we repeated the shortlist and the original 50-epoch controls. Eligible candidates required positive average gains and adequate acquisition on both seeds. Mean acquisition broke near ties. The selected schedules were TED G and CauAug I.

The development results include negative outcomes. Shortening the schedule alone lowered validation A-Dice on seed 17 to 58.27 for TED and 57.27 for CauAug. The formal comparison incorporates changes to training augmentation and foreground weighting. The CauAug schedules also differ in distillation strength. The results cannot isolate a causal effect of epoch count.

- [Reproduce the tables and validation decisions](REPRODUCTION.md)
- [All development comparisons](results/development.csv) and [configuration decisions](results/choices.json)
- [Five-seed foreground Dice](results/by_seed.csv), [paired changes](results/paired_by_seed.csv) and [protocol comparison](results/protocol_summary.csv)
- [Changes by site](results/site_comparison.csv), [selected epochs](results/training_summary.csv) and [execution record](results/execution.json)
