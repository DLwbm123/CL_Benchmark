# Common-backbone comparisons and control experiments

We evaluated TED and CauAug on the same ResUNet32 backbone and training budget as the other six-site prostate segmentation methods. We also examined how current-task background supervision affected two regularization methods on cardiac CT and how prostate mask interpolation affected training and evaluation.

## Domain-incremental segmentation

After screening three distillation weights per method on the first three validation sites (seed 17), we fixed 0.01 for TED and 0.001 for CauAug. All ten six-site test trajectories used seeds 1–5, 150 epochs per site, the final checkpoint, and 42,750 updates. Scores are means ± sample SD across seeds. The first two rows are the existing ResUNet references.

| Method | Foreground Dice at acquisition (%) | Final A-Dice (%) | BWTR (%) | RMA | E-FWT (pp) |
|---|---:|---:|---:|---:|---:|
| Sequential | 68.39 ± 2.03 | 36.15 ± 4.20 | −59.48 ± 7.95 | 1.318 ± 0.077 | 12.66 ± 1.83 |
| ER | 63.83 ± 1.86 | 50.70 ± 4.21 | −27.59 ± 7.22 | 1.217 ± 0.069 | 11.99 ± 0.85 |
| TED | 50.93 ± 2.18 | 26.52 ± 3.98 | −56.82 ± 8.67 | 0.835 ± 0.069 | 6.19 ± 0.99 |
| CauAug | 68.25 ± 1.41 | 38.22 ± 3.59 | −53.09 ± 6.50 | 1.343 ± 0.015 | 15.88 ± 1.61 |

TED achieved lower acquisition scores than Sequential on all six sites on average. For CauAug, mean acquisition was similar to Sequential. On the first five sites, mean Dice fell from 59.92% to 31.89% during the final update. This decline occurred in all five seeds. Individual sites followed different trajectories, with particularly large losses on BIDMC and HK.

![Foreground Dice on the first five sites at acquisition, before the last update and at the end. Error bars show one sample standard deviation across five seeds.](results/domain/retention.png)

The earlier U-Net runs yielded 71.85 ± 5.74% for TED and 78.73 ± 3.21% for CauAug. They used different seeds, input handling, training schedules, supervised losses, checkpoint selection and inference normalization. The difference between protocols therefore combines several effects. See the [seed scores](results/domain/by_seed.csv), [stage matrices](results/domain/matrix.csv), [per-site scores](results/domain/by_site.csv) and [validation choices](results/domain/locked.json).

### Validation check with fixed ResUNet weights

Across the 17 validation cases, each single-slice input was evaluated twice with the same weights. We used either frozen training statistics or normalization statistics from the slice being evaluated. The last two columns give the mean change on the first five sites between stages five and six. Differences were calculated before rounding.

| Method | Final Dice with frozen statistics (%) | Final Dice with slice statistics (%) | Paired difference (pp) | Last update with frozen statistics (pp) | Last update with slice statistics (pp) |
|---|---:|---:|---:|---:|---:|
| TED | 22.15 ± 4.89 | 20.00 ± 4.60 | −2.14 ± 6.85 | −24.88 | −19.71 |
| CauAug | 40.69 ± 4.70 | 47.86 ± 3.14 | +7.17 ± 2.62 | −15.85 | −13.58 |

Slice statistics raised the final mean Dice for CauAug in all five seeds. Four of five TED seeds had lower scores. Both methods still lost performance on the first five sites during the last update. The [validation results](results/validation/summary.csv) describe sensitivity to inference normalization. They leave the test scores above unchanged.

## Class-incremental segmentation

We compared current-task cross-entropy (CE) with unbiased cross-entropy (UCE) at the second and third stages. For each method, the loss branches shared the first-stage checkpoint, initialization, and ordering of training samples. Online EWC and SI used the same regularization settings within each pair. We reused the earlier Sequential and ER pairs. For ER, the loss on replayed samples was held constant. FG-7 averages foreground Dice over all seven structures in the final whole-heart segmentation.

| Method | FG-7 with CE (%) | FG-7 with UCE (%) | UCE minus CE (pp) | Difference on the five earlier classes (pp) | Difference on the two new classes (pp) |
|---|---:|---:|---:|---:|---:|
| Sequential | 18.63 ± 0.47 | 22.09 ± 2.91 | +3.46 ± 3.10 | +4.54 | +0.73 |
| Online EWC | 18.04 ± 0.51 | 23.58 ± 3.81 | +5.54 ± 4.02 | +7.22 | +1.35 |
| SI | 18.87 ± 0.40 | 22.22 ± 3.13 | +3.35 ± 2.82 | +4.97 | −0.68 |
| ER | 18.30 ± 0.88 | 49.82 ± 4.44 | +31.52 ± 4.51 | +43.64 | +1.23 |

All four methods had higher FG-7 with UCE for all five seeds. The increase varied substantially across methods. [Paired comparisons](results/class/all_methods.csv) also give task-specific A-Dice, BWTR and RMA. The [stage summaries](results/class/cells.json) cover the new EWC and SI runs.

## Mask interpolation

We compared the original mask processing with pixel-center nearest-neighbor resampling under matched training conditions. Each method used five seed pairs. The original arm here is the matched control for this study. The original published table used earlier runs. Entries in the last three columns are changes in foreground Dice, in percentage points.

| Method | Original training and scoring | Nearest training and scoring | Both changed | Scoring only | Training with scoring fixed to nearest |
|---|---:|---:|---:|---:|---:|
| Sequential | 34.81 ± 4.29 | 34.22 ± 3.70 | −0.59 ± 2.03 | −0.17 | −0.42 |
| Online EWC | 35.51 ± 3.62 | 35.44 ± 3.84 | −0.07 ± 1.29 | −0.11 | +0.04 |
| ER | 49.74 ± 0.96 | 49.95 ± 1.27 | +0.21 ± 0.89 | −0.43 | +0.63 |

All three mean changes were below 0.6 points in absolute value. ER ranked first, followed by Online EWC and Sequential under both conditions. Individual seed changes varied. For example, the Sequential differences ranged from −3.20 to +2.45 points. [The four scoring combinations](results/masks/by_seed.csv) use 0 for the original processing and 1 for nearest-neighbor masks. In the [contrast table](results/masks/summary.csv), the first digit specifies the training labels and the second the scoring labels.

## Additional sensitivity analyses

Excluding UCL from the final scoring averages preserved the direction of the BWTR comparison with Sequential for all seven exemplar replay methods on Domain-CL and all six on Organ-CL. On Organ-CL, ER and GEM switched order. [Full and reduced averages](results/ucl.csv) use the original training sequences.

The mean paired difference in final FG-7 between CLIP-CIS and CoNuSeg was 0.30 percentage points. Resampling the five training seeds and nine test patients together gave a [95% percentile interval](results/crossed.json) from −2.94 to 3.60 points. Both methods were evaluated on the same patients.

## Reproduction

The [reproduction guide](REPRODUCTION.md) describes the standard-library checks, the private training dependencies, and which inputs are required. [Execution summary](execution.json). The protocols cover [the ResUNet adaptations](protocol.md), [current-task supervision](class_protocol.md), [mask interpolation](mask_protocol.md), and [the normalization check](validation_protocol.md).
