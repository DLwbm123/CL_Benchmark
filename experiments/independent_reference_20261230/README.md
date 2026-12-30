# Sensitivity of RMA to the independent training reference

We trained 40 independent models using foreground-weighted cross-entropy and kept the original continual-learning predictions fixed. The analysis covers 17 methods in each of the domain and organ streams. All values use seeds 1–5 and the original held-out cases.

## Main findings

The alternative independent reference raised mean foreground Dice from 54.56% to 58.41% across the five incremental sites and from 67.92% to 68.80% across the three incremental organs. The UCL means remained below 30% in both streams. The relative improvement at UCL was too small to establish that the independent models reached a performance ceiling.

| Independent reference (mean ± sample SD, %) | Original | Weighted |
|---|---:|---:|
| Domain, sites 2–6 | 54.56 ± 0.98 | 58.41 ± 1.21 |
| Domain, UCL | 27.12 ± 1.40 | 29.26 ± 1.09 |
| Organ, tasks 2–4 | 67.92 ± 0.61 | 68.80 ± 1.44 |
| Organ, UCL | 26.42 ± 1.94 | 29.13 ± 3.22 |

## Method order and interpretation

All 136 pairwise orderings of five-seed mean RMA in each stream were preserved. Some individual seeds gave different orderings. Changing the denominator did affect whether mean RMA exceeded one.

| Stream | Above one with original reference | Above one with weighted reference | Methods crossing from above to below one |
|---|---:|---:|---|
| Domain | 15/17 | 11/17 | GEM, DER++, GPM, PNN |
| Organ | 6/17 | 4/17 | Sequential, SI |

For Sequential, mean RMA changed from 1.318 to 1.223 in the domain stream and from 1.031 to 0.999 in the organ stream. A ratio above one is possible when a learner at acquisition outperforms an independently initialized model. Averaging ratios gives more weight to differences on tasks with lower reference scores. For instance, domain DER had a mean RMA of 1.015 against the weighted reference, while the mean signed gap was −0.79 percentage points.

## Comparison across streams

With all post-first tasks included, the mean acquisition gap relative to independent training was higher for new sites than for new organs for each of six common image replay methods under both reference choices. The following table gives the signed gap in Dice percentage points. Excluding UCL changes only the averaging set.

| Method | Domain original | Organ original | Domain weighted | Organ weighted | Domain weighted excluding UCL | Organ weighted excluding UCL |
|---|---:|---:|---:|---:|---:|---:|
| ER | +8.27 | -0.69 | +4.41 | -1.56 | +1.62 | -0.69 |
| GSS | +8.92 | -0.79 | +5.07 | -1.66 | +2.08 | -0.81 |
| GEM | -0.96 | -32.46 | -4.81 | -33.33 | -8.22 | -38.99 |
| A-GEM | +3.58 | -20.16 | -0.28 | -21.03 | -3.49 | -19.96 |
| DER | +3.07 | -6.19 | -0.79 | -7.07 | -2.76 | -1.43 |
| FDR | +3.68 | -17.74 | -0.17 | -18.61 | -3.74 | -16.14 |

With UCL excluded under the alternative recipe, the direction held for five of six methods. For DER, the mean difference between the two streams changed sign. Its acquisition gap was −2.76 points for sites and −1.43 points for organs. RMA for the same comparison was 0.957 and 0.983, respectively. This exception limits generalization of the cross-stream pattern to other reference and task choices.

## Files and scope

The prespecified training recipe kept the original budget and endpoint. The alternative loss weights were 1 for background and 8 for foreground. All independent models used the same rule. The original and new references are reported together. This sensitivity analysis does not estimate the effect of retraining the continual learners with foreground weighting. Absolute performance and forgetting of the fixed learners are unchanged.

[Reproduction details](REPRODUCTION.md) · [Task-level references](results/site_summary.csv) · [Method summaries and ranks](results/method_summary.csv) · [Per-seed results](results/seed_metrics.csv) · [Cross-stream comparisons](results/gap_sensitivity.csv)
