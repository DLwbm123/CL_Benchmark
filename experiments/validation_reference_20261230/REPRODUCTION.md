# Independent reference analysis

Run `python -B compare.py` with Python 3.10 or later. This uses only the standard library. The script resolves inputs and outputs relative to its own directory.

```text
compare.py
inputs/
    acquisition.csv
    weighted_last.csv
results/
    endpoints.csv
```

All Dice values use a 0–100 scale. Files must contain complete task and seed sets.

- `acquisition.csv` contains the fixed continual acquisition Dice and the original independent CE reference in columns `scenario,method,task,seed,acquisition,independent`. There are 680 records across 17 methods per scenario, eight tasks in total and five seeds. The original reference must agree across methods.
- `weighted_last.csv` contains the prior weighted CE run in columns `scenario,task,seed,val_dice,test_dice`. Its 40 final test scores define the `weighted` reference.
- `endpoints.csv` contains 80 training outcomes in columns `scenario,task,seed,recipe,best_epoch,best_val,last_val,best_test,last_test`. Each run covers 150 epochs. The training program chooses the earliest maximum of the mean foreground Dice over all validation patients evaluated every epoch. The endpoint file supplies that checkpoint and the final checkpoint. This analysis cannot reconstruct validation histories from endpoints alone.

For each task, the script selects A or B using the five-seed mean of `best_val` alone. A wins ties. All five seeds and all methods use the same recipe for a given task. The six references are `old` (original CE), `weighted`, `a_best`, `b_best`, `selected_last` and `selected_best`. Best always denotes selection on validation data. The two selected references use the same recipe, allowing paired comparison of checkpoint rules.

For each seed, RMA averages acquisition divided by the independent test score over tasks. Gap averages acquisition minus that score in percentage points. The first task is excluded. Task means are equally weighted, and reported means and sample SDs are over five seeds. RMA is uncapped. A zero reference makes every ratio summary using it undefined. The corresponding CSV cells are empty, and absolute differences remain available.

The script overwrites the following result tables in `results/` after validation.

| File | Contents |
|---|---|
| `selection.csv` | Validation means, SDs and chosen recipe for each task |
| `reference_by_seed.csv` | Epochs, validation scores and test scores by task and seed |
| `site_summary.csv`, `scenario_summary.csv` | Test reference means, SDs and paired changes. Scenario summaries also include counts of method means strictly above one, changed ranks and strictly reversed method pairs |
| `method_summary.csv` | Acquisition, RMA and gap by method. Rank 1 has the highest unrounded mean RMA within a scenario. Exact ties share a rank |
| `seed_metrics.csv` | Per-seed metrics with and without UCL |
| `gap_sensitivity.csv` | Domain minus Organ comparisons for ER, GSS, GEM, A-GEM, DER and FDR, paired by seed. The `without_ucl` scope excludes Domain task 4 and Organ task 2 |
| `zero_references.csv` | All zero denominators by task, seed and reference. Only the header is written when there are none |

## Training and selection

This analysis varies the independent reference in the Domain-CL and Organ-CL streams. The first task in each stream is excluded from RMA by definition. All continual models, acquisition Dice values and original train, validation and test splits are held fixed. The [earlier reference experiment](https://github.com/DLwbm123/CL_Benchmark/tree/ad62a7efd348722b50cd91d6a93243ac6680bb92/experiments/independent_reference_20261230) supplies the aggregate inputs, including the ResUNet acquisition scores for TED and CauAug. The cardiac CT and foundation model comparisons are outside this experiment.

| Stream | Tasks in order | Output |
|---|---|---|
| Domain | HK, ISBI, UCL, ISBI 1.5, I2CVB (2–6) | One binary head |
| Organ | UCL, LiTS, FeTS (2–4) | Four binary heads, one active |

The two UCL entries share the same split and use different heads. Each task uses the original prepared 256 by 256 slices. For each task, seed (1 to 5) and recipe, initialize ResUNet32 mid independently. Fit for 150 epochs using a fresh permutation each epoch, batch size eight with the incomplete batch retained, FP32 weights, a BF16 training forward pass and FP32 evaluation with the stored batch-normalization statistics. Each epoch evaluates the full validation cohort for that task. Within a patient, pool predicted and reference foreground voxel counts and their intersection across the available slices. Average the resulting Dice scores equally across patients. Report percentages.

* A uses the original input scale, no extra augmentation and pixelwise cross-entropy with background and foreground weights of 1 and 8. Normalize by total pixel weight. SGD has zero momentum and weight decay, with learning rate 0.008 for epochs 1–80 and 0.004 thereafter.
* B uses slice-wise min–max normalization and the sum of unweighted cross-entropy and batch foreground soft Dice loss, with 1 added to the Dice numerator and denominator. AdamW uses weight decay 0.0001 and a cosine learning rate from 0.001 to 0.00001. During training apply random left–right flips, rotations within 12 degrees, affine scale factors from 0.85 to 1.15 and translations of up to 0.06 along each axis in normalized coordinates. Sample images bilinearly and labels by nearest neighbor. Apply gamma in [0.75, 1.35], add a brightness shift within ±0.05 and clip to [0, 1].

Keep the earliest epoch attaining the highest validation mean and also epoch 150 from each run. Select one recipe per task using the five-seed mean of the validation maxima. Choose A for exact ties. Complete and lock all 80 validation decisions and eight recipe choices before scoring either checkpoint on the original test split. Report both recipes for every seed. The independent models receive additional optimization and validation selection, while the continual acquisition scores retain the original checkpoint policy. Changes across recipes combine several training factors. The chosen reference is the best by this specific validation procedure. It does not bound achievable performance.

## Reproducing the fits

Aggregate analysis can run without training data. Training requires authorized access to the prepared HDF5 images, integer labels and patient boundaries. The implementation uses PyTorch 2.7.1 with CUDA 12.8 and cuDNN 9.7.1, h5py and NumPy. The network is defined in `backbone/ResUnet.py`.

In a separate fresh output directory copy `src` and create empty `state`, `results`, `weights` and `private` directories. Put the copied `src` on `PYTHONPATH`, set `ROOT_PATH` to the repository root, `SOURCE_PATH` to the source directory if different and `DATA_PATH` to the directory containing `Domain_Prostate` and `Task_incre`. Set `CUBLAS_WORKSPACE_CONFIG` to `:4096:8`. The worker expects one visible GPU identified by its UUID in both `CUDA_VISIBLE_DEVICES` and `DEVICE_UUID`, and an integer `DEVICE_INDEX`.

Run `python -B -u - < src/worker.py` once per integer `UNIT` from 0 through 79. Units 0–39 are A and 40–79 are B. The task index is the quotient of (UNIT modulo 40) divided by five, starting from zero in the table order. The seed is (UNIT modulo five) plus one. See `src/jobs.py` for sample counts. Each unit writes its own recovery snapshot every 25 epochs. The worker checks objective values and gradients for weighted cross-entropy, batch counts, validation scores after reloading and optimizer step counts. Keep weights and case-level counts private.

After all units finish, run `python -B - < src/lock.py`. Then repeat the worker command with `UNIT=80` for the test pass. This produces `results/endpoints.csv` and `results/history.csv`. The latter records all 12,000 epochs of training loss and validation Dice. Store aggregate outputs separately from the released results when rerunning.

## UCL stability analysis

We specified a learning-rate check after viewing UCL training and validation trajectories and before collecting test scores in this experiment. It leaves the two-recipe comparison intact. The motivation was a large spread across the five validation maxima and a training loss spike in one Organ run. Recipe C repeats B only for the UCL entries with the same seed assignments, augmentation, objective and duration. The cosine schedule starts at 0.0003 in place of 0.001 and ends at 0.00001. This adds ten fits. For each of the two heads we require the five-seed mean validation maximum to be at least as high as B and the lowest validation maximum to increase strictly. Both checks must pass for both heads to meet the combined criterion. The two heads see the same patients. We report both outcomes regardless of the criterion.

Use the default `SERIES=0` for the primary analysis above. For the follow-up use a separate clean output directory with the same layout, point `initial_state` to the completed primary state directory and set `SERIES=1`. Use the same worker command with `UNIT` set to 50–54 and 65–69. Run `python -B - < src/decision.py` to record the validation criterion, then use `UNIT=80` for test evaluation. The two output files are `stability_history.csv` and `stability_endpoints.csv`.

For the aggregate analysis put the latter file next to `results/endpoints.csv`. Run `python -B check_stability.py` after `compare.py`. The output `stability_summary.csv` reports the two UCL results and the validation criterion. The output `stability_rma.csv` reports the result of a fixed substitution of C for UCL, leaving every other task and the main ranking unchanged. These are descriptive analyses. Both configurations and all seeds are retained.
