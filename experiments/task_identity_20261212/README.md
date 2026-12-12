# Organ-CL task identification and detection of unseen tasks

This folder contains a fixed evaluation of 6 methods × 5 seeds × 4 stages. Each sequence has a known-task reference and two task-inferred settings. The images are the same in every paired comparison. The initial comparison was run before the separate feature-stability investigation. No segmentation models were retrained.

Read the [Chinese report](结果.md), [stage tables](分项表.md) and [frozen protocol with the empty-block correction](协议.md). The summary and the 30 r-indexed JSON files contain organ-level aggregates, confusion matrices and OOD metrics only. Each stem rM_S denotes method index M (0 SGD, 1 online EWC, 2 ER, 3 DAN, 4 CIT Organ, 5 SAM + LoRA without prompts) and seed S from 1 to 5. O2 is the identifier for the last configuration in the archived SAM code. All fractions and changes in JSON are on the unit scale. Multiply by 100 for percent or percentage points.

## Rebuilding the tables

From this directory, run the following on the provided aggregates. No data or GPU is needed.

```sh
python - < summarize.py
python - < analysis.py
```

## Repeating inference with a private checkpoint archive

Use a **fresh output directory** containing the Python sources only, with no previous results. Set ROOT_PATH to the absolute root of a compatible archive and use the project Python environment with PyTorch, NumPy, h5py and the benchmark dependencies. The study used Python with PyTorch 2.7.1 and CUDA 12.8. The code looks for the following layout. A local symlink can supply an existing code tree.

- ROOT_PATH/data/Task_incre contains UtahI.h5, UCL.h5, Lits.h5 and brain.h5 with images in H×W×slices order, binary labels and zero-based inclusive case ends per split.
- ROOT_PATH/experiments/20261026/code is the benchmark source snapshot. ROOT_PATH/experiments/20261026/runs/cit_organ_sN holds the CIT test log, configuration and checkpoints directory.
- The results directory next to ROOT_PATH contains seq-taskincre subfolders sgd, ewc_on, er and dan. Seed directories 001 through 005 contain T0_latest.pth through T3_latest.pth. Each parent has its original test logs with the Dice matrix. The archive uses a fixed task order.
- ROOT_PATH/experiments/20261208_organ/run67 holds the [SAM worker](../foundation_models_organ_20261208/sam/worker.py), the Segment Anything package under vendor and the original ViT-B weights under weights/a.pth. Each formal/sN_O2 contains s01.pt through s04.pt and its original test.private.json. Private case records stay in place. The runner reads only the organ scores from this file.

The control script assumes GPUs 6 and 7 in the original environment. Use only on an authorized machine with those devices available. The two lanes share the first preflight timestamp and a 23-hour cap. Configure cache and temporary directories on the output volume. Both checks must succeed before formal evaluation.

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
STEP=check python - < control.py && STEP=run python - < control.py
python - < analysis.py
```

The preliminary check uses seed 1, first and last checkpoints and one current-task score at each checkpoint. During formal evaluation the archive check covers all 300 seen task/stage pairs. Legacy results use the original foreground/background mean except for SAM. The primary analysis always uses foreground Dice. Wrong-head predictions have a different semantic label and thus zero overlap with the target organ. Every scored volume contains the target. We compute this decomposition using the oracle case score and the image-only routing decision, with no test ID input to the router.

The Mahalanobis comparison adapts the tied-covariance Gaussian score of [Lee et al., NeurIPS 2018](https://papers.neurips.cc/paper_files/paper/2018/hash/abdeb6f575ac5c6676b747bca8d09cc2-Abstract.html) to one pooled case descriptor per volume and a fixed 10% shrinkage term. It does not use multilevel score fitting or input perturbation. The positive class in our FPR95 is the unseen task. The reported operating point is descriptive and never applied to select heads.
