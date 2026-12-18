# Foreground evaluation for continual segmentation

Run `python rebuild.py` from this directory with Python 3.9 or newer. The script uses the standard library. It reconstructs seed scores and sample standard deviations, checks them against the score files, and counts pairwise ranking changes. All inputs are aggregate scores from existing test predictions or evaluations of the original saved weights. No model was trained for this update.

## Scoring

Compute 100 times twice the intersection divided by the sum of the predicted and reference volumes, for each patient and target foreground label. Average within a task over patients and target labels. Tasks receive equal weight. A-Dice averages final scores. BWTR is 100 times the average relative change from acquisition to the final stage over earlier tasks with positive acquisition Dice within each seed. In the organ stream, the prostate score at acquisition and at the end was zero for GPM in seed 5 and CLNet in seed 2. Each affected seed therefore uses two defined ratios. All seeds and zero scores enter A-Dice and RMA. RMA averages each post-first acquisition score divided by its corresponding independent reference. Domain E-FWT averages future minus initial Dice for all 15 ordered stage and future-site pairs. Scores are percentages, differences are percentage points, and RMA is a ratio.

The six sites are BIDMC, HK, ISBI, UCL, ISBI 1.5 and I2CVB, in that order. The organ sequence is left atrium, prostate, liver and brain tumor. U-Net runs use seeds 41, 43, 47, 53 and 59. The remaining five-run rows use seeds 1 through 5. The U-Net training schedule and model selection differ from the main ResUNet protocol.

Cardiac task scores use the central 100 slices with the channels available at each task. They cover MYO, LA and LV, then RA and RV, then AA and PA. For the joint output, score the central 150 slices. FG-7 weights the seven structures equally. WCD averages eight labels per slice with an empty match worth one. DAN uses the controller trained with each head in the primary joint prediction. The alternative controller and GPM settings appear only in sensitivity results.

## Findings

The whole-heart scores ranked 52 of 231 method pairs in opposite orders. Of these, 22 reversed consistently in all five seeds and 40 remained reversed across all nine leave-one-patient-out subsets. In Organ-CL, mean Dice on the first three organs for Sequential went from 63.09% at acquisition to 1.76% after the final stage. In the default domain stream, the seven exemplar replay configurations had less negative BWTR than Sequential and slightly lower mean E-FWT.

## Files under scores/

- `tasks.csv`, `future.csv` and `metrics.csv` contain the acquisition and final scores, independent references, future scores, initial scores and per-seed summaries. Joint training has no sequential transfer measures. In the class stream the supplementary group includes two additional methods and three sensitivity settings.
- `heart.csv` contains the per-structure results. `stages.csv` tracks the three cardiac examples by stage. `scoring.csv` gives the four sequential scoring rules used for aggregation sensitivity. The intermediate rules remove background and then omit double-empty slices per structure. The last rule pools voxels per volume.
- `pairs.csv`, `ranks.csv`, `sensitivity.csv` and `reversals.csv` give the ranking analysis. In the last file sfg, nemp and fg refer to slice foreground, slice foreground excluding double-empty slices, and FG-7.
- `contrasts.csv` reports paired score differences and 95% percentile limits. The crossed intervals use 20,000 paired resamples of seeds and patients within sites. Seed-only intervals enumerate all 3,125 draws. Leave-one-patient-out counts and crossed intervals are supplied as summaries. They require the underlying case data for independent recomputation.
- `orders.csv` and `buffer.csv` use one fixed seed. `alternate.csv` gives five-seed results for two previously evaluated orders. `masks.csv` reports foreground, foreground with background and foreground with nearest-neighbor mask resizing at fixed predictions.

The scoring script works from released task-level measurements. Patient-level data, original segmentations, weights and private paths are excluded.
