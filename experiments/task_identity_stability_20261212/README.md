# Stable features for task inference in Organ-CL

This is a paired, exploratory follow-up to the [original routed comparison](../task_identity_20261212/README.md). Its question is whether a mismatch between the encoder that created each prototype and the encoder used at inference can explain a loss in task identification. The segmentation checkpoints, class semantics, training order and held-out cases are unchanged. There is no segmentation fine-tuning. The incremental router trains by accumulating case means and within-task scatter; it retains no raw training images for future stages. Task boundaries and the outgoing task label are known during training. At inference, the router receives only image tensors and the grouping of slices into cases.

- **moving** is the original deep representation at each stage. The centers of older tasks remain in the coordinates in which they were learned. DAN's fixed first branch is a control.
- **fixed** uses the first checkpoint as a stationary encoder for all task means and all queries. Each segmentation output still comes from the current model. For DAN, keep the first branch. For SAM, keep the first Q/V adapter with the shared frozen base.
- **compact** uses the first frozen convolution, batch normalization and ReLU, or the frozen SAM patch embedding. It pools channel energy after spatial centering to unit-length 16×16 descriptors before volume averaging.
- **input** uses 16×16 pooled gray levels after per-slice min-max normalization. This control does not depend on learned representations. Its routing results are deterministic across seeds. The segmentation scores can vary.

[Protocol and stopping rule](协议.md) · [Scoring and cost checks](复核说明.md) · [Selection record](decision.json) · [Results](结果.md) · [Tables](分项表.md) · [Sensitivity analysis](敏感性分析.md)

## Recompute from aggregate records

Run at this directory using Python 3.10+ and the included numeric records. These steps do not fit models or read patient images.

```sh
python - < aggregate.py
python - < select_route.py
python - < report.py
python - < diagnostics.py
python - < export.py
```

The [model-level summary](summary.csv) has 54 rows. The [per-seed table](per_seed.csv) has 270 rows, with one known-ID comparison and eight image-based comparisons per model/seed. The gap in these CSVs is known-ID Dice **minus** routed Dice. The delta field in the underlying JSON is the opposite signed difference. Blank cells denote undefined or inapplicable measures. These settings share the same 30 checkpoint sequences.

For optional independent checks, run check_metrics.py with NumPy, SciPy and scikit-learn. The check compares distances and ROC conventions to independent library implementations and tests consistency of the aggregate records. Regenerate the two figures with Matplotlib and NumPy by running mechanism.py and figure.py. All plotting and table input is aggregated. Neither script reads private data.

The validation stages contain only seen-task decisions. The primary route is selected once for all six methods using the validation rule specified in the protocol. The secondary distances and input control are never candidates for post-hoc selection. All JSON scores use fractions. Each rM_S file contains task-level aggregates for method index M and seed S. The method order is SGD, online EWC, ER, DAN, CIT Organ, SAM + LoRA. Paired differences are computed before seed aggregation. The input-only comparison and repeated use of the same validation or test cases do not provide independent samples across seeds.

## Archive-based rerun

The [original archive layout](../task_identity_20261212/README.md) and an independent, empty output directory on a data volume are required. Use the Python sources from this folder, excluding prior results, logs and the selection record. Run the original evaluation in its own fresh directory first. Set ORIGINAL to the absolute directory containing its successful results and original start timestamp, and ROOT_PATH to the checkpoint archive. Use a new experiment budget for an independent replication. Never reset the original timer on a retry. The shared controller checks GPU 6 and GPU 7 before each step and enforces a 23-hour total from the initial preflight. Set the cache and temporary directories on the data volume. The project archive supplies the Python dependencies. Run only on authorized devices.

```sh
set -eu
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
STEP=valid python - < control.py
STEP=compact python - < control.py
python - < aggregate.py
python - < select_route.py
STEP=final python - < control.py
python - < aggregate.py
python - < report.py
python - < diagnostics.py
python - < export.py
```

The final pass checks the locked decision before reading test images. The first frozen encoder stays separate from the current segmenter. The chosen cosine route performs an independent predicted-head forward pass for every seen case. Other settings use exact semantic scoring from the corresponding oracle case and selected head. Known identity never enters the selection rule. The compact validation step reuses a task mean when that whole task routes correctly or fails in full. Mixed outcomes require rescoring the individual volumes. The reported times are synchronized wall times on non-exclusive GPUs, not dedicated-device benchmarks. The data, per-case features and masks, personal identifiers, and model checkpoints are not distributed.

The final step times the selected and control systems inline. The distribution omits unused launcher options. The archived timing and run resource metadata refer to the original execution. Reproducing the reported summaries from the aggregate files does not require an archive, a network connection or a running GPU job.

## Plots

![Validation evidence for the feature mismatch](validation.png)

![Final-stage segmentation and task identification with early-stage OOD evaluation](routing.png)
