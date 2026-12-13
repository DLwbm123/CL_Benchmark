# Four targeted benchmark checks

These analyses cover archived numerical failures, fixed testing of medical continual segmentation methods, sensitivity to domain order, and the reliability of rankings. The project includes no new method search. The Chinese [results report](结果.md) is the main entry point.

## Rebuild from aggregate scores

From this directory, run `python -B - < rebuild.py` with Python 3.11 or later, NumPy and matplotlib. Rebuilding is CPU-only. It reads fixed summaries, recomputes the historical reference and ranking analyses from the included aggregate inputs, and regenerates the CSV files, diagnostic plots and results report. The three sources of uncertainty are training seed, test patient conditional on site, and their crossed resampling. Recreating patient intervals from scratch requires the controlled case counts, which are not distributed.

| Output | Interpretation |
|---|---|
| [scores](tables/scores.csv) | Mean, sample SD with denominator 4, and marginal percentile intervals |
| [paired](tables/paired.csv) | Within-seed contrasts with their own intervals and sign counts. A positive difference means the first term is larger |
| [seeds](tables/seeds.csv) | Five seed scores or differences for each complete group |
| [stage scores](tables/stage_scores.csv) | Site-level averages. Physical site IDs stay fixed as training order changes. Stage zero is untrained |
| [ranking](tables/ranking.csv) | First-place frequencies, full-order concordance and sensitivity to leaving one site out of the endpoint |
| [class split](tables/class_split.csv) | Fixed archived Class-CL snapshots evaluated independently on validation and test. Match status requires all six seen-task cells to fall within 0.1 points of the logs |
| [organ archive](tables/organ_archive.csv) | Replayed historical final scores and differences from recorded values |
| [stability](summary/stability.json) | Whole-seed resampling, within-seed ordering, leave-one-seed-out checks and differences of differences |
| [execution](summary/execution.json) | Duration, allocated bytes at audit, effective updates and stage completion checks |

All Dice values are on a 0–100 scale. BWT and forward transfer are differences in points. BWTR reports the average relative change multiplied by 100. RMA is a ratio to a standalone reference. Empty fields mean that a statistic is inapplicable or not identifiable. Never pool tracks. A change in first place for an inferred reference or a variation range has no performance interpretation. The principal historical RMA reference uses matching independent runs. The constants in the project code are a sensitivity analysis.

## Protected run

For authorized data custodians, the training and evaluation scripts use the working directory as a dedicated output volume. Copy just `src/` to an empty directory on that volume. Set `ROOT_PATH` to the private benchmark root. Its layout is defined in [common.py](src/common.py). Required inputs are the original HDF5 splits under `data`, the historical project checkout under `experiments/20261026/code`, and the sibling `results` tree with the original log headers and staged checkpoints. The repository contains the matching backbone and multihead interfaces. The medical evaluations additionally depend on the controlled author-network snapshots and their validation selections in `20261110_alignment_window` and `20261110_unet5_window`, component adapters and authorized upstream source trees. The prior medical runs are required to test the same snapshots.

Set `DEVICE_INDEX` and `DEVICE_UUID` to one matching GPU, and `PY_main` and `PY_prior` to the two interpreter bin directories. The recorded GPU runtime used PyTorch 2.7.1 with CUDA 12.8 and cuDNN 9.7. Source modules also use the project dependencies and h5py. Invoke `python -B - < src/launch.py` once per block, setting the environment variable `BLOCK` to its two-digit number. Use the same output root for all blocks. The first GPU block starts the joint wall clock. Blocks 04 and 06 can overlap on that same device. The launcher refuses to write into the distributed result bundle.

| Block | Prerequisites and function |
|---|---|
| 01, 03 | Training-only precision and timing checks, then graph equivalence and buffer tests |
| 10 | CPU audit of weight finiteness, training flags, numerical examples and repeated test logs |
| 02, 11 | Stage-by-stage validation reproduction and fixed medical tests, then paired statistics and a direct numerical verification |
| 04 | After 03, train the two prespecified nondefault orders without reading the test split |
| 05, 08 | After 10, reproduce the Class diagnostics, check the numerical correction on the training data and verify selected organ snapshots |
| 12 | After 11, 05 and 08, check archive differences and summarize the Class diagnostics |
| 06, 13 | After 05, run the fixed LwF correction, evaluate, summarize and check the resulting task scores |
| 15, 16 | After repair, reproduce the failed Class-CL test provenance check on the one valid LwF trajectory. Compare that checkpoint with the corresponding validation data. The original two rejected probes are preserved in the execution count |
| 17, 18 | Run the targeted local-label split check, then export the split-specific matrices and corrected LwF test readout |
| 19 | After 17, audit all DAN validation cells at the original single-slice batch size. Keep the primary classification unchanged |
| 09 | Optional timing guard. Only after 06 while 04 is still working on seeds 1–3, schedule the two seed-5 orders on the same device. Block 04 skips each saved complete sequence. Wait for both workers before 07 |
| 07, 14 | After 04 and 06, apply the time-only default-order rule, evaluate every order and verify the final records. Finish 11, 12 and 13 before 14 |

The training job is capped at 23 hours for the entire workspace. It stops writes at 38 billion allocated bytes, with a 256 MiB per-file limit. Respect the stricter of local resource policy and these limits. Repeated runs can differ slightly because training uses accelerated kernels. Training orders and test selection are locked before readout. Scripts never use test scores to select a hyperparameter, a checkpoint or the fallback path. The default-order decision is recorded in `summary/ordering.json`. Source and computation differences must be reported if the archival fallback is active.

## Reproducibility and scope

The [protocol](协议.md), [execution note](执行补记.md) and [archive note](核验补记.md) distinguish locked comparisons from diagnostic readouts. The stability audit uses each complete vector of five training seeds. The 3,125 ordered bootstrap draws of five seeds are exhaustively enumerated. They are resamples of five observations. Each fixed-site patient bootstrap uses 20,000 paired draws and NumPy generator seed 20261212. The same case and seed indices are used for all methods and permutations in each comparison. The crossed intervals are descriptive, conditional on these sites and tasks. No familywise significance or population-level claim follows from their width.

Only original scripts, configuration notes and aggregate outputs are included. There are no scans, subject identifiers, case scores, serialized models, account details or redistributed third-party implementations. The two medical methods use their project-specific adaptations. Historical adapters in the RMA table are a different group. The whole-heart diagnostics use targeted evaluation paths and must not be used as a leaderboard.
