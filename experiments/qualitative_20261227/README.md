# Frozen inference for qualitative continual segmentation comparisons

The study compares initial acquisition with final performance on the same test planes. All predictions came from existing checkpoints. There was no training, new test-time tuning or replacement of the five-seed benchmark estimates.

## Verification

| Series | Seed used for the images | Method and stage pairs | Target checks | Slice predictions |
|---|---:|---:|---:|---:|
| D · Domain-CL, UCL | 4 | 12 | 12 | 1,200 |
| C · Class-CL, cardiac CT | 2 | 12 | 12 | 16,200 |
| O · Organ-CL | 3 | 14 | 38 | 19,318 |
| F · SAM with cumulative LoRA expansion, site B | 5 | 5 | 5 | 1,270 |
| Total | | 43 | 67 | 37,988 |

The 67 checks compare new test-set predictions with archived volume scores at the finest available level for each record. The maximum absolute discrepancy was below 0.000003 Dice percentage points. Each evaluation of a slice by a method at a stage counts once. The three inference workers completed in 244 seconds of elapsed time. The additional server footprint including private masks and the selected planes remained below 16 MB.

Run `python -B check.py` from this directory using the Python standard library to reproduce the seed decisions, count the checks and verify the reported score differences from the aggregates. This check requires no patient records.

## Selection and interpretation

For each experiment and each of the five seeds, form a vector of the illustrated scores. Select the seed with the smallest root mean square distance from the component-wise five-seed mean. Apply this seed to all methods in the experiment.

- D compares Sequential, TED and CauAug on UCL after stages 4 and 6. The two medical approaches use the archived ResUNet checkpoints and their original slice-wise normalization.
- C compares Sequential, EWF and MiB after stages 2 and 3 on the mean of right atrium and right ventricle Dice from the joint output. The final comparison includes all cardiac labels. The DAN prediction joins the corresponding task branches.
- O compares Sequential, ER and DAN with the appropriate organ head. It evaluates the left atrium after stages 1 and 4 and liver after stages 3 and 4.
- F evaluates a separate domain order at site B after stages 2 through 6, using the cumulative adapter state, shared decoder and original batching.

At the selected seed, choose the case whose vector of three-dimensional foreground Dice scores lies nearest the mean vector for that target. Among planes retaining at least half of each target's maximum cross-sectional area in that case, choose the one whose two-dimensional Dice vector lies nearest the case vector. Both distances are unweighted root mean square differences. All nine selected planes passed the area condition. The optional fallback for disjoint structures was unused. The two additional cardiac levels use the same patient as the right heart comparison and the corresponding target groups. Supplement-only comparisons use all eight final comparators. The extra left-heart level was added for anatomical coverage after display review, without changing inference or the initial selections.

These are illustrative, score-based selections. Comparisons of overall performance use all test cases and all five seeds. The archived right-heart means for EWF change from 15.33 to 15.70 and those for MiB from 70.32 to 72.03. ER retains more of its liver Dice (92.09 to 88.89) than its left atrium Dice (64.12 to 12.10). The SAM site B means go from 83.34 to 48.80, 66.02, 82.30 and 78.09.

## Contents and controlled reproduction

- `results/verification.json` contains counts and the maximum discrepancy. `results/aggregate.json` lists test averages by method, stage and target, the archived average and the maximum discrepancy at the recorded comparison level. For Class-CL the overall score averages all seen foreground classes. The right-heart scores used to choose the illustrations are in the archive.
- `results/archive.json` contains five-seed summary statistics and the seed-selection vectors. Vector entries follow the method order above, with the earlier stage first within each pair. For O, both atrium entries precede both liver entries within each method. The order for the plotted columns can differ from the vector order.
- `src/protocol.py` and `src/support.py` specify the input layout, seed selection and checkpoint paths. `src/infer.py` and `src/control.py` perform checkpoint loading, inference, score checks and resource monitoring. `src/launch.py` is a portable replacement for the site-specific job launcher.
- `src/audit.py`, `src/sample.py` and `src/planes.py` verify the outputs, choose representative planes and cache registered image and mask arrays in the private workspace. `src/pack.py` streams those planes to `src/plot.py`. All figures stay in that workspace.

For an authorized reconstruction, use a fresh private working directory containing the provided `src` folder. The original benchmark HDF5 files, model implementations, archived scores and checkpoint trees must be available through `ROOT_PATH` and optionally `RESULTS_ROOT`. Those resources are not distributed in this folder. The inference environment used Python 3.12, PyTorch 2.7.1 with CUDA 12.8, NumPy, h5py, the dependencies of the archived models, GNU timeout and three CUDA devices. Set `DEVICE_INDICES` to three comma-separated physical indices in O, C, D/F order before running `python -B src/launch.py`. Only use devices allocated for this purpose. The run uses an eight-hour shared timeout and a 4.5 GB storage guard.

On a private workstation with NumPy, Pillow, ReportLab and pypdf, use `python -B src/pack.py | python -B src/plot.py` with access to the private cache. To include the original two plots above the new site B panel, set `RECOVERY_PDF` to the existing source figure. If provided, `python -B src/merge_review.py` also assembles the review file. Font embedding uses Arial if it is locally available and falls back to Helvetica.

Display windows, orientation and field of view are identical across methods in each row. The main and final-comparison views include every predicted pixel for the displayed labels. The detail alternative magnifies the annotated anatomy and can omit remote false positives. No components were removed. Patient images, individual results, selection indices, masks, model weights, private logs and figures are excluded from this release.
