# Domain-CL transfer with TED and CauAug

This directory supplies the U-Net rows of the six-site prostate MRI comparison.
The same five training seeds (41, 43, 47, 53, 59) index the two methods and
the independent references. Each stage uses the checkpoint selected from
that site's validation data. Test scores play no role in selecting weights.

## Recompute the results

Run the command below from this directory with Python 3.10 or later.
It uses only the standard library and the two public input tables.
It checks the reported means and sample standard deviations. It also
recreates the two summary files if they are absent.

```sh
python3 -B - < rebuild.py
```

- [Stage and site scores](tables/stage_site.csv) contain 410 rows. Per method and seed there are 21 scores for previously learned and current sites, 15 scores for future sites and five untrained target-site scores. Stage 0 is only required for sites 2 through 6.
- [Independent models](tables/references.csv) give the 25 final single-site scores, selected epochs and training step counts. [Training losses](tables/training.csv) give the epoch means for the 25 completed runs.
- [Five paired runs](tables/seeds.csv) give the inputs to the [summary](tables/summary.csv). Dice scores and BWTR are percentages, E-FWT is in percentage points and RMA is a ratio. All SDs use the sample denominator of four.

The acquisition score uses all six diagonal entries. RMA uses sites 2 through 6.
For each seed and target, divide the method's current-site Dice by the
corresponding independent score before averaging the five ratios. The
independent model is a plain U-Net shared by the two methods as a common
reference. Each fit starts from the seeded initialization and uses only the
data from its own site.

For E-FWT, subtract the untrained score for target site i from the score
after each stage t before i. Average the 15 differences within each seed.
The untrained mean in the output weights target i by i minus one. Each
patient contributes the mean of background and prostate Dice for the
whole volume. Each site gives equal weight to its patients.

## Recompute from controlled data

See the [frozen evaluation protocol](protocol.md), the [five-seed training
code](../medical_unet_five), the [U-Net adapters](../medical_shared_backbone)
and the [original stage evaluation](../benchmark_checks_20261212/src/clinical.py).
The two upstream implementations have the same backbone and initialized
parameters at every seed. Their input transforms remain method-specific.
The script for the independent models uses the shared supervised loss,
slice-wise min--max scaling and no continual-learning mechanisms.

These scripts use the existing controlled environment and do not include
MRI volumes, patient records, third-party sources, or model weights.
The recorded environment was Python 3.12, PyTorch 2.7.1 with CUDA 12.8,
cuDNN 9.7.1, NumPy 1.26.4 and h5py 3.16.0. The forward pass uses one slice
per batch and restores batch normalization buffers. CUDA graph capture
avoids changing this evaluation batch size. Single-site training uses
single precision and the original cuDNN settings. Backend scheduling may
affect exact training trajectories.

For a controlled rerun, set the environment variables below before invoking
the corresponding source file from standard input with the source
directory on PYTHONPATH. Use a separate empty output directory per study.

| Variable | Meaning |
| --- | --- |
| ROOT_PATH | Benchmark root with the original experiments and data trees |
| REF_PATH | Parent of the two original author source checkouts |
| ADAPTER_PATH | Directory with the existing component loaders |
| DATA_PATH | Directory containing the six prostate HDF5 files |
| COUNTS_PATH | Directory with the earlier per-case test counts for all seen sites |
| RUN_DIR | Private run directory with private and tables subdirectories |
| DEVICE_UUID, CUDA_VISIBLE_DEVICES | The same single GPU UUID |
| DEVICE_INDEX | Physical index of that GPU for status logging |

1. The forward evaluation in [future.py](src/future.py) reads the six
   validation-selected snapshots per seed from the two archived training
   batches. Run once per ARM value (ted and cauaug). The stage-zero
   baseline is the untrained network generated using the original model
   constructor and seed. Each method's input pipeline is paired across
   stage zero and subsequent stages for the same target site. All 50
   acquisition checks at sites 2 through 6 require exact agreement in
   per-case pixel counts before future-site scores are accepted.
2. [independent.py](src/independent.py) trains a fresh model per site and
   seed. Set LANES to 1 and LANE to 0 for serial execution, or use LANES
   equal to 2 with LANE equal to 0 and 1 in separate workers. The latter
   partition was used here. The first maximum validation epoch is locked
   before opening the test data for that model.
3. [export.py](src/export.py) verifies site cohorts and exports only
   aggregate tables. For production keep FUTURE_ONLY unset. The public
   rebuild script computes the metrics from those tables.
