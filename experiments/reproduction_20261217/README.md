# Reproducing the segmentation comparisons

Run the commands below from this directory in a checkout of this commit.
The first command uses only the Python 3 standard library and the CSV files in
`scores/`. It does not need medical images, model weights or a GPU.

```sh
python rebuild.py
```

| Paper | Output from the script | Inputs in scores/ |
|---|---|---|
| Table 3 | Sequential A-Dice, BWTR, RMA, WCD and FG-7 | sequential.csv, reference.csv, cardiac_scoring.csv |
| Table S7 | Foreground scores and BWTR with the correct head | retention.csv |
| Table S13A and Fig. 2 | Pairwise order changes for 22 methods, five seeds and 231 pairs | cardiac_scoring.csv, support.csv, ranges.csv |
| Table S13B | Joint prediction by structure at the end of each stage | joint_structures.csv |
| Table S14 | Domain and organ foreground scores, change in A-Dice | domain.csv, organ.csv, masks.csv |

All Dice and BWTR values are percentages. Summaries use the arithmetic mean
and sample standard deviation over the five seeds of each method. RMA is a
ratio. Changes in percentage scores use percentage points. Missing results
for unseen structures are left blank. A reported zero is a measured value.

## Reading the inputs

- In `sequential.csv`, dti denotes task i scored after training up to t.
  The acquisition scores in `reference.csv` are independent ResUNet results for
  the corresponding seed and task. A-Dice averages d31, d32 and d33. BWTR
  averages the relative changes of the two earlier tasks. RMA averages
  d22 and d33 divided by their separate reference scores.
- In `retention.csv`, the organs are left atrium, prostate, liver and brain
  tumor. Each of the first three organs is scored at acquisition and again
  after training on the fourth organ. BWTR averages the three relative
  changes within each seed before combining seeds. The additional column
  uses the same predictions with background included for the five methods
  shared with Table 4.
- The four columns of `cardiac_scoring.csv` use the same final joint
  predictions on the central 150 slices. WCD includes all eight classes per
  slice. SFG removes background. Both count double-empty masks as one.
  NEMP also omits slices where both masks are empty for a given structure.
  It retains false positives and averages the remaining slices within each
  patient and structure. FG is FG-7, which pools voxel counts within each
  volume before computing Dice. Each patient and structure has equal weight.
- A reversal requires strict opposite signs of two differences in unrounded
  five-seed means. The all-seeds count also requires the same two signs in
  each matched seed. The gap threshold is strictly above five points for
  both scores. The program recomputes the full-cohort and leave-one-seed-out
  comparisons. For the patient omissions it summarizes the released
  number of supporting subsets per reversed pair (`support.csv`, blank for
  pairs without a reversal) and nine sorted totals per comparison
  (`ranges.csv`). Repeating the patient omissions or patient bootstrap from
  scratch requires controlled patient-level measurements.
- In `domain.csv` and `organ.csv`, fg is foreground Dice and ad averages
  the foreground and background scores. The suffix nn denotes the same
  predictions with nearest-neighbor masks. The masks file gives agreement
  between target masks by site and over all patients. Columns organ_1 to
  organ_4 follow the Table S7 order. Joint is the joint training reference.

## Sequential from CT volumes

Use the full repository at this revision so that `backbone/ResUnet.py` is
available. The code uses Python 3.10 or later, NumPy, h5py, nibabel,
scikit-image and PyTorch. The array reconstruction was checked with Python
3.12, NumPy 2.2.3, h5py 3.16.0, nibabel 5.3.2 and scikit-image 0.25.2.
The scoring implementation supports PyTorch 2.6 and 2.7.1. Use the PyTorch
build appropriate for the device. Run the small local tests with
`python -m unittest -v`.

**Inputs.** Use the authorized CT images, corresponding seven-structure masks
and ordered study split. Files follow the names `ct_<key>_image.nii.gz`
and `ct_<key>_label.nii.gz`. The split is a JSON object. Each key in
the lists is a digit string, preserving leading zeros.

| Field | Shape | Order |
|---|---|---|
| train | three lists of 15 | acquisition stage, then case |
| val | three lists of 2 | acquisition stage, then case |
| test | one list of 9 | shared order for all four outputs |

All 60 case keys must be distinct across these lists. The three tasks
and the joint readout use the same nine held-out cases. Supply the
authorized study split for exact replication. Drawing a fresh split of the
same size changes the comparison. The preparation tool also accepts the
controlled benchmark mapping produced by the earlier mapping utility.
Images, masks, case identifiers, split files and checkpoints stay outside
this repository. Use new, private output directories for each command.

```sh
RAW_DIR=/path/to/pairs SPLIT_FILE=/path/to/split.json OUTPUT_DIR=/path/to/arrays python prepare.py
```

The program reads both native voxel spacings, resamples to 1 mm isotropic
spacing with nearest-neighbor labels, pads and center-crops to 256 by 256,
then standardizes each cropped image volume. Task files use the central
100 slices. The joint file uses 150. The label codes in model order are
205, 420, 500, 550, 600, 820 and 850. Stage groups contain 3, 2 and 2
structures. The local background label is zero.

**New training.** Repeat for SEED values 1 through 5 with an unused RUN_DIR
for each seed. Select a single training device in the environment.

```sh
DATA_DIR=/path/to/arrays RUN_DIR=/path/to/run1 SEED=1 TRAIN=1 python baseline.py
```

The Sequential baseline uses a single eight-channel ResUNet. During training
the positive labels are offset by 0, 3 and 5 respectively. The loss is
cross-entropy over all channels. Each stage has 150 epochs with shuffled
batches of eight slices, SGD at 0.008 and one halving after 80 epochs.
The last batch is retained. The model carries over between stages.
Each last-epoch checkpoint is fixed before test scoring. Validation scores
are logged separately. Training on different software and devices may
produce different weights.

**Score existing weights.** Supply the three corresponding state dictionaries
named `T0_latest.pth`, `T1_latest.pth` and `T2_latest.pth` for the selected
seed. Use this mode without TRAIN.

```sh
DATA_DIR=/path/to/arrays CHECKPOINT_DIR=/path/to/weights RUN_DIR=/path/to/scores1 SEED=1 python baseline.py
```

Both modes write `metrics.json` with the lower-triangular task scores, the
joint per-structure means at each stage and final Table 3 metrics.
Task-conditioned evaluation restricts logits to the channels available at
the queried task and merges predictions of earlier structures into its
local background. Joint evaluation predicts one label from all structures
seen by the evaluated stage. Predictions and references are pooled within
each volume for the structure scores. Only the last stage uses all seven
foreground structures. The script reads the study's independent reference
scores for RMA.
