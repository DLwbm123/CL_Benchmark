# Independent training with validation-selected references

The independent reference improved by **12.70 Dice points for Domain-CL** and **6.41 points for Organ-CL** over the previous weighted cross-entropy endpoint. Both comparisons cover the tasks after the first. Continual model outputs were fixed. The changes affect RMA and the acquisition gap. The other benchmark metrics are unchanged.

| Stream | Original CE | Earlier weighted CE | Selected recipe, last | Selected recipe, validation best | Change vs earlier weighted CE (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Domain-CL | 54.56 | 58.41 | 71.27 | 71.11 ± 4.13 | +12.70 |
| Organ-CL | 67.92 | 68.80 | 75.16 | 75.21 ± 5.28 | +6.41 |

Numbers are test foreground Dice percentages. Dispersion is the sample standard deviation over five training seeds. Each seed contributes the unweighted mean across tasks. Calculations use unrounded values. A selects checkpoints from weighted CE training. B adds augmentation and slice normalization and uses a Dice plus CE objective with AdamW. For each task we chose one recipe across five seeds by validation mean before test scoring. See [protocol and reproduction](REPRODUCTION.md).

## Which tasks improved?

| Stream | Task | Recipe | Validation | Earlier weighted CE | Last test | Selected test | Change (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Domain | HK | B | 80.18 ± 2.37 | 69.94 | 86.36 | 85.75 ± 1.26 | +15.81 |
| Domain | ISBI | A | 83.47 ± 0.73 | 71.56 | 71.68 | 71.79 ± 1.09 | +0.23 |
| Domain | UCL | B | 45.64 ± 18.02 | 29.26 | 44.80 | 45.51 ± 19.35 | +16.25 |
| Domain | ISBI 1.5 | B | 83.67 ± 2.23 | 53.25 | 69.56 | 71.02 ± 2.77 | +17.76 |
| Domain | I2CVB | B | 77.68 ± 0.87 | 68.02 | 83.96 | 81.48 ± 1.80 | +13.46 |
| Organ | UCL | B | 47.51 ± 19.18 | 29.13 | 47.51 | 46.89 ± 16.24 | +17.76 |
| Organ | LiTS | A | 94.38 ± 0.13 | 92.67 | 93.31 | 93.21 ± 0.14 | +0.55 |
| Organ | FeTS | A | 83.45 ± 0.36 | 84.60 | 84.65 | 85.52 ± 0.40 | +0.92 |

The largest increases occurred for ISBI 1.5, UCL, HK and I2CVB. UCL remains highly variable in the two-recipe analysis. Only seven patients are used for training and two for validation at this site. The two UCL entries have separate models and share the patient split.

## Training recipe and checkpoint choice

| Stream | A last | A best | A/B best | A best − A last | A/B best − A best | A/B best − A/B last |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Domain-CL | 58.43 | 60.31 | 71.11 | +1.88 | +10.80 | -0.16 |
| Organ-CL | 69.10 | 72.47 | 75.21 | +3.36 | +2.74 | +0.05 |

The last three columns are paired test differences in points. The largest gain in Domain-CL came from allowing a second recipe. Among the selected recipes, choosing the best validation epoch instead of epoch 150 changed mean test Dice by −0.16 and +0.05 points. Checkpoint choice mattered more within A alone. The earlier weighted run and the replicate A have separate trajectories. Comparisons of endpoint choices use the same trajectory.

## Sensitivity of acquisition estimates

| Stream | Original RMA > 1 | Earlier weighted > 1 | A/B > 1 | Changed ranks vs original | Reversed pairs vs original |
| --- | ---: | ---: | ---: | ---: | ---: |
| Domain-CL | 15 | 11 | 5 | 5 | 3/136 |
| Organ-CL | 6 | 4 | 0 | 4 | 2/136 |

Each stream has 17 methods. Rank 1 corresponds to the largest unrounded mean RMA. The leading two methods remain CauAug and TED for Domain-CL, and CLIP-CIS and CIT for Organ-CL. Sequential Domain-CL RMA declined from 1.318 to 1.008, with a mean acquisition deficit of 3.56 points. RMA averages task ratios, so its direction can differ from the mean absolute gap. Excluding UCL yields 0.930 for this method.

For the six exemplar replay methods, the following differences subtract Organ-CL from Domain-CL. The gap is acquisition Dice minus reference Dice, in points. The direction of the RMA difference changes for four of the six methods when excluding UCL. The comparison depends on the task mix.

| Method | RMA difference | RMA excluding UCL | Gap difference | Gap excluding UCL |
| --- | ---: | ---: | ---: | ---: |
| ER | 0.053 | -0.115 | -0.32 | -8.78 |
| GSS | 0.074 | -0.108 | 0.44 | -8.19 |
| GEM | 0.356 | 0.181 | 22.22 | 19.69 |
| A-GEM | 0.292 | 0.025 | 14.46 | 5.39 |
| DER | 0.088 | -0.165 | -0.01 | -12.41 |
| FDR | 0.277 | -0.019 | 12.14 | 1.31 |

## Separate UCL optimization check

The spread of validation scores and an early training loss spike in one Organ seed motivated ten additional UCL fits. We recorded the decision rule before scoring the main test set. C uses the same settings as B with the initial learning rate reduced from 0.001 to 0.0003.

| Stream | B validation | C validation | B minimum | C minimum | B test | C test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Domain-CL | 45.64 ± 18.02 | 75.67 ± 1.67 | 22.32 | 74.24 | 45.51 ± 19.35 | 74.04 ± 5.20 |
| Organ-CL | 47.51 ± 19.18 | 76.01 ± 1.95 | 19.21 | 72.67 | 46.89 ± 16.24 | 73.48 ± 2.94 |

The prespecified validation criterion was **met**. In both streams the minimum validation score across seeds had to increase and the mean had to remain at least as high as B. We show the UCL substitution separately for either outcome.

| Stream | A/B mean | UCL replaced by C | A/B RMA > 1 | With C > 1 | Sequential RMA with C |
| --- | ---: | ---: | ---: | ---: | ---: |
| Domain-CL | 71.11 ± 4.13 | 76.82 ± 1.46 | 5 | 0 | 0.879 |
| Organ-CL | 75.21 ± 5.28 | 84.07 ± 1.01 | 0 | 0 | 0.790 |

Reducing the initial learning rate increased the UCL mean and reduced the seed spread in both heads. The epoch-150 UCL test means were 75.19% and 76.03%. We retained validation-selected checkpoints under the original rule. With the UCL substitution, no method had a five-seed mean RMA above one. Individual tasks or seeds can still exceed one. Relative to the original CE reference, 3 of 136 RMA pairs reversed in Domain-CL and 1 of 136 in Organ-CL. The first two places in each stream remained unchanged.

All 90 fits completed 150 epochs. The validation maxima and all reported validation and test endpoints were checked against the histories and within-patient foreground counts. Test scores played no role in recipe or checkpoint selection. The seed variation does not quantify uncertainty from resampling patients. See [method results](results/method_summary.csv), [the UCL sensitivity analysis](results/stability_rma.csv) and [the per-seed reference table](results/reference_by_seed.csv).
