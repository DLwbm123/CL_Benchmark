# Final segmentation across earlier tasks

For each method in each sequence, the final checkpoint predicts every earlier task. The overview includes the first five prostate MRI sites, the two earlier cardiac structure groups and the first three organ targets. An expanded comparison includes the final task and two patients per target. The existing stage-wise SAM plot remains separate.

## Protocol

- The common columns use Sequential, Online EWC, ER, DAN and the pooled Joint reference. The main comparison adds TED, MiB and CLNet for the three respective settings. The extended site and cardiac panels add CauAug and EWF.
- The illustration seeds were held fixed from the [prior selection](../qualitative_20261227). They are 4 for Domain-CL, 2 for Class-CL and 3 for Organ-CL. All are original test splits.
- The six-site models are evaluated after site six. Each site's evaluations use its corresponding seen-site branch when applicable. The cardiac model after task three predicts all seven structures jointly. The three cardiac levels come from the same two patients, with no exclusion of off-target classes. The matched DAN output combines the branches used by the original whole-heart evaluation. Organ-CL uses the relevant target head at task four.
- Preserve the eight earlier non-SAM planes. On additional sites, take the patient closest to the mean case vector across the chosen methods, measured by root mean squared error in foreground Dice. Choose a different patient using the next nearest eligible vector. For the second cardiac patient use the mean over all seven labels. Among slices with at least half the patient's peak area per target, take the closest to that patient's scores. All 26 panel positions passed the area cutoff. A UCL input and mask shared by two settings occupy corresponding positions in the overview. They provide a matched visual example under different training histories.
- Image direction, grayscale window and crop are fixed across methods. All positive pixels, including remote false positives, remain visible. The optional error view separates missed foreground, false positives, correct foreground and incorrect anatomical labels. Final masks show what is segmented at the end of a sequence. Measuring forgetting requires a score at acquisition as well.

## Results

| Series | Recomputed checks | Retained checks | Slice predictions |
|---|---:|---:|---:|
| Six prostate sites | 35 | 7 | 7,210 |
| Joint whole-heart output | 0 | 7 | 9,450 |
| Four organ heads | 0 | 24 | 12,702 |
| All | 35 | 38 | 29,362 |

Each method and evaluation target counts once. The new pass comprised 6,510 slice predictions from existing weights and took about 54 seconds across three accelerators. The maximum score discrepancy across all checks was below 0.000001 percentage points. The private server outputs occupied under 8 MB. No model was trained.

The examples show why a single retained target does not establish retention across the sequence. For instance, with the illustrated Organ-CL seed the final ER model attained mean patient foreground Dice of 89.5% on liver, 13.7% on left atrium and 0.3% on prostate. These values describe the indicated seed. The benchmark tables retain their original five-seed estimates.

## Verification and local use

Run `python -B check.py` from this directory for the public aggregate checks. The standard-library script verifies the final checkpoint stages, complete coverage, counts and agreement with the archived scores. It also checks the reused scores when the previous results directory is available.

Rebuilding visualizations requires authorized access to the private environment from the prior selection, including the registered HDF5 tests, original model implementations, frozen weights and prior per-case outputs. In a fresh private workspace with this `src` folder, configure `ROOT_PATH`, `INITIAL` (the earlier private run), the same model dependencies and an authorized comma-separated device `POOL`. Use private paths for caches, temporary files and logs. Create the empty folders `private`, `logs`, `state`, `reports` and `plots`. Run `python -B src/plan.py`, then `python -B src/launch.py` to start the resource-limited controller. It allocates three devices from the permitted pool, with a one-hour hard timeout and a 2.5 GB guard. Require all three return codes in `state/exit_1.json` to be zero before proceeding.

Run `python -B src/examples.py` to validate the outputs and prepare the selected planes. In the private workspace, `python -B src/stream.py | python -B src/draw.py` renders the grids with NumPy, Pillow, ReportLab and pypdf. An existing SAM figure can be appended through `SEQUENCE_PANEL`. Only use a private connection for the array stream. Patient records, slice locations, images, individual masks, checkpoints and manuscript files are excluded.
