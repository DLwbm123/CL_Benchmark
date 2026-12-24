# Reproducing the six-site comparison

## Recompute the public tables

Run `python -B aggregate.py` in the release directory with Python 3.10 or later. Only the standard library is required. The program reproduces the development decision, checks the ten test records against the frozen configuration, recalculates the metrics and prints two LaTeX table rows. Summary CSV files are rebuilt from the seed records. The public data consist of aggregate scores. No per-patient measurements or images are distributed.

Each test matrix contains six stages by six sites. The diagonal gives acquisition and the last row gives the final scores. BWTR uses the first five sites with positive acquisition. All five qualified in every run. RMA uses the same independently trained references as the other shared-schedule methods for sites 2–6. E-FWT subtracts the corresponding initialized model scores for the 15 future-site entries. Seed SDs use the sample denominator.

## Development candidates

All models use 256 × 256 inputs. SGD has no momentum or weight decay. The learning rate is 0.008 for 80 epochs and 0.004 for the remaining 70. Batch size is eight with an incomplete final batch where needed. Distillation starts at site two (0.01 for TED, 0.001 for CauAug).

On development seeds 17 and 23, both methods compared the original common schedule (variant 0) to a lower rate at sites 2–6 (variant 2, one tenth of each scheduled rate). TED also tested min–max scaling within each slice and clipping to [0.001, 0.99] at the standard rate (variant 1). TED variant 2 includes that scaling. CauAug uses per-slice min–max scaling and its cross-kernel transform throughout. The same test transform is reused at each stage within each seed. Each development checkpoint was evaluated both with stored and per-slice BN statistics. No persistent BN state changed during evaluation.

We used all 17 validation patients, averaging first within each site. The decision in [decision.py](src/decision.py) requires an increase in final Dice on both development seeds, at least two points on average and at most a three-point mean acquisition loss. At each schedule the per-slice BN variant is compared with stored BN. Candidate schedules are then compared in order with the retained option and the original reference. The choices were locked before evaluating them on seeds 1–5. Some previously trained weights and the same historical test split had already been used in earlier studies. CauAug reused unchanged shared-schedule weights and was scored again under the selected inference rule.

## Authorized data environment

The training and prediction checks require the same private six-site data environment, historical checkpoints, and upstream author repositories as the [earlier comparison](../controlled_comparisons_20261220/REPRODUCTION.md) and [medical schedule](../medical_schedule_20261221/REPRODUCTION.md). Keep data and weights in a separate workspace. The reference runtime used Python 3.12, PyTorch 2.7.1 with CUDA 12.8, NumPy 1.26.4 and h5py 3.16.0.

Set ROOT_PATH to the archive root with data/Domain_Prostate, references, experiments/20261026/code and the original experiments/20261220_02 run. Use a fresh experiments/20261223_03 folder containing src and empty state, logs, results, private, tmp, cache and weights directories. Put src on PYTHONPATH. The recorded controller takes the Unix launch time in state/start. DEVICE_INDEX, DEVICE_UUID and CUDA_VISIBLE_DEVICES identify the reserved device. The original dispatcher targets physical device 7. It validates the prior trajectory, runs the development candidates, locks the choices, evaluates all formal seeds, and verifies the final matrices. The clock and storage limits are enforced across retries. A process-exit check was corrected during the run. Completed checkpoints and the initial deadline were retained.

After the run, score.py uses the final weights and the authorized data to check all 310 sets of patient counts, score the same predictions with the alternative masks and compute the 20,000 paired bootstrap replicates (RNG seed 20261212). The diagnostic code in diagnose.py also requires earlier medical-schedule counts. Means of foreground recall, volume ratios and false positive volume divided by ground truth volume weight patients within sites, then sites and seeds equally. The private resampling and inference checks cannot be repeated from site averages alone.
