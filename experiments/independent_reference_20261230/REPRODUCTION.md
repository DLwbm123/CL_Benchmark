# Recomputing the independent-reference comparison

Run `python -B recompute.py` from this directory with Python 3.10 or later. The five-seed analysis uses the Python standard library and the two input files below.

* `inputs/acquisition.csv` contains 680 aggregate rows, one for each method, post-first task and seed. Its columns give the foreground Dice at acquisition and the original independent reference. The 17 methods in each stream exclude pooled joint training. The cardiac CT stream and foundation models are outside this comparison.
* `results/reference.csv` contains the validation and held-out patient-mean Dice percentages of the 40 fixed end-of-training models. Only the test scores enter RMA. The corresponding `results/training_summary.csv` records the optimizer steps, losses and validation endpoints. No case-level values are released.

The acquisition data are from the existing [foreground scores](https://github.com/DLwbm123/CL_Benchmark/blob/7b54187ae1455d53bc0338e9eaf1418b5ece9ecb/experiments/foreground_20261218/scores/tasks.csv). For TED and CauAug, the ResUNet results from the [foreground weighting comparison](https://github.com/DLwbm123/CL_Benchmark/tree/3ce64341bfa567e605460ec8dfe75d0ef0f1a3f5/experiments/foreground_weight_20261225) supersede the two historical U-Net series. This analysis uses the diagonal of the task-by-stage Dice matrix for each method. Each scenario, task and seed has one reference shared across methods. The input construction was checked against the reported mean and sample SD of the original RMA for all 34 method entries, including the additional organ methods.

## Metric definitions

At a fixed training seed, divide Dice at acquisition by the independent Dice for each task after the first and average these ratios with equal task weights. The gap in percentage points averages the signed differences using the same tasks. Calculate the mean and sample SD across five seed-level values. Do not floor, cap or replace ratios. A zero reference would make the corresponding ratio undefined and stop the numerical report. An acquisition score of zero with a positive denominator is retained.

- `site_summary.csv` reports the original and alternative independent scores, their paired changes and validation scores.
- `method_summary.csv` and `seed_metrics.csv` report the reference scores and acquisition scores, ratios, gaps and two exclusion rules. Ranking uses the unrounded mean RMA within a scenario. A positive rank gain is a numerical move toward rank one. Each reference determines its own lowest-scoring task. The UCL exclusion always removes the same task in both versions.
- `gap_sensitivity.csv` compares the six common exemplar methods across the two streams, with and without UCL in the averages. Differences are descriptive. The streams have different targets, data sizes and independent scores. The six methods share the same references, so their comparisons are correlated.

## Training protocol

The alternative independent reference is a controlled sensitivity analysis. All existing continual-learning predictions, seed assignments, splits and task orders remain fixed. The additional models were initialized separately for each task and seed. No weights were transferred between sites or organs. There was one prespecified recipe and no selection on held-out rankings, Dice or proximity to any RMA target.

Use the original prepared HDF5 files and splits with 256 by 256 single-channel slices and integer masks. The two streams use separate prostate models. Site and task numbers are one-based.

| Stream | Independent fits per seed | Output |
|---|---|---|
| Domain | HK, ISBI, UCL, ISBI 1.5, I2CVB (2–6) | One binary head |
| Organ | UCL, LiTS, FeTS (2–4) | Four binary heads, corresponding head active |

Each run used ResUNet32 mid, pixelwise cross-entropy with background and foreground weights 1 and 8, summed over the batch and divided by the total pixel weight. This weighting was used previously in the benchmark. We trained for 150 epochs with batch size eight including the incomplete batch, no momentum or weight decay, SGD learning rate 0.008 for epochs 1–80 and 0.004 thereafter. Each epoch used one permutation without replacement. Model weights and loss were FP32 with a BF16 forward pass. At inference we used FP32 and stored batch-normalization statistics. No extra image transforms, prompt, replay or distillation were used. The final epoch was fixed in advance. Validation checked the endpoint, and all 40 checkpoints were locked before test evaluation. For each patient pool the foreground voxel counts over the evaluated slices, then average Dice across patients within the task.

The original CE scores came from archived models. Implementation details including minibatch permutations and floating-point arithmetic can differ between the archived and new fits. This comparison quantifies sensitivity to the reference recipe. It does not isolate a pure loss effect or estimate how continual learners would perform if retrained using that recipe.

## Running the training code with authorized input data

Only the aggregate analysis is self-contained. The dataset maintainers govern access to the prepared images and labels. The reference environment used Python 3.12, PyTorch 2.7.1 with CUDA 12.8, cuDNN 9.7.1, NumPy 1.26.4 and h5py 3.16.0. The network definition is `backbone/ResUnet.py`. No private paths or account settings are needed.

In a separate fresh output directory, copy `src` and create empty `state`, `logs`, `results`, `weights`, `private`, `cache` and `tmp` directories. Set `ROOT_PATH` to the repository root, `SOURCE_PATH` to the source directory containing the backbone if different, `DATA_PATH` to the directory containing `Domain_Prostate` and `Task_incre`, and put the copied `src` on `PYTHONPATH`. Set `CUBLAS_WORKSPACE_CONFIG` to `:4096:8`. Keep cache and scratch paths inside the output area. The training utility expects a single visible GPU identified by its UUID in both `CUDA_VISIBLE_DEVICES` and `DEVICE_UUID`, and an integer `DEVICE_INDEX`.

Use `python -B -u - < src/worker.py` with `UNIT` set to an integer from 0 through 39, once per unit. See `src/jobs.py` for the task and seed mapping. A unit writes one checkpoint, overwriting only its own recovery snapshot every 25 epochs. The program checks the objective and gradient against PyTorch weighted cross-entropy, verifies batch-normalization counters and checks stored masks and patient boundaries. Complete the 40 units before writing the endpoint lock with `python -B - < src/lock.py`, then use the same worker entry with `UNIT=40` for the fixed test pass. Only the resulting aggregate `results/reference.csv` is required for analysis. Keep checkpoint files, training traces and per-case counts private.
