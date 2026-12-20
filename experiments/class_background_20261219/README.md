# Current-task background handling and replay on cardiac CT

We compared sequential training and experience replay (ER) on the three-stage MM-WHS stream. Both methods used the same five seeds, initialization and order of current examples. For each method and seed, the CE and UCE branches shared the first stage. We switched the loss for current examples in stages 2 and 3 only. The two ER branches used the same 32-slot reservoir, draw schedule, historical-label loss and separate forward passes. Consequently, ER with current CE still uses the historical-label rule for replayed examples.

## Results

Each entry is a mean ± sample SD over five training seeds on the same nine held-out patients. FG-7 is the mean 3D foreground Dice (%) across seven structures, using one eight-channel whole-heart prediction. Old 5 comprises MYO, LA, LV, RA and RV. New 2 comprises AA and PA. The comparison is a post-hoc sensitivity analysis of the original split.

| Method | Current loss | FG-7 | Old 5 | New 2 |
|---|---|---:|---:|---:|
| Sequential | CE | 18.63 ± 0.47 | 0.00 ± 0.00 | 65.21 ± 1.64 |
| ER | CE | 18.30 ± 0.88 | 0.03 ± 0.04 | 63.98 ± 3.01 |
| Sequential | UCE | 22.09 ± 2.91 | 4.54 ± 4.29 | 65.94 ± 1.32 |
| ER | UCE | 49.82 ± 4.44 | 43.66 ± 5.53 | 65.21 ± 2.68 |

With CE, ER minus Sequential averaged −0.33 ± 0.96 FG-7 points and was positive in two of five seeds. With UCE the difference was +27.73 ± 6.05 points and positive in all five. The within-seed difference between these two gains averaged +28.07 ± 5.84 points. Under UCE the gain came from the earlier structures (+39.12 points), with a small mean decline on the last two (−0.74 points). These contrasts are specific to this ER implementation and measure variation across training seeds. The historical-label rule was held fixed, so its separate contribution remains unknown.

## Reconstruct the tables

Run `python -B verify.py` here with Python 3.10 or later. The script uses the standard library to verify the stage entries, recompute Dice and BWTR, and check the paired summaries across all metrics. [Stage means](results/stages.csv) repeat the shared first stage for each branch. [Per-seed results](results/seeds.csv) and [paired summaries](results/summary.csv) also give task-conditioned A-Dice, BWTR, RMA and the historical WCD score. WCD uses slice averaging including background. The RMA denominators are the independent training references already reported in [the reference table](../foreground_20261218/scores/tasks.csv). [Execution summary](execution.json) records the runtime and numerical checks. All 50 distinct stages finished 28,200 updates each.

## Reproduce training with authorized data

1. Use the environment and four HDF5 inputs described in [the cardiac evaluation guide](../class_test_20261213/README.md) and follow [the fixed protocol](protocol.md). The scripts import the [data loader](../class_test_20261213/src/paired_train.py) and [evaluation functions](../class_test_20261213/src/core.py). Set `ROOT_PATH` to a private benchmark root with `data/MMWHS` and the benchmark code under `experiments/20261026/code`. A clean checkout of this repository can supply the code directory. The public worker includes a fallback for the legacy replay loss used in the numerical self-check. The actual training loss is computed by the same vectorized function in both environments.
2. Set up a new private working directory at `$ROOT_PATH/experiments/20261219_01` with empty `state`, `logs`, `private`, `weights`, `results` and scratch folders. Copy this release's `src` folder there. Put the new source folder and the repository's `experiments/class_test_20261213/src` on `PYTHONPATH`. Use PyTorch 2.7.1 with CUDA 12.8, h5py, NumPy and the project dependencies. Use a private temporary directory and private caches on the data volume.
3. The controller checks physical GPU 4 and requires at least 30 GiB of free memory. Bind `DEVICE_UUID` and `CUDA_VISIBLE_DEVICES` to that GPU's UUID and set `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=1` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. From the private working directory write the initial Unix timestamp in seconds to `state/start` once, then run `python -B -u - < src/control.py`. Retain the original timestamp on any restart. The run stops before 24 h or 35 GB. Test scoring starts only after all four cells for a seed are fixed.
4. Keep weights, buffers, per-patient counts and image data private. For each seed the worker produces four aggregate JSON records and updates the two summary tables. The stage table contains one row per seed, method, current loss and stage. The task columns are the foreground means for tasks already seen.
