# SAM and MedSAM continual segmentation experiments

This run evaluates four SAM ViT-B update strategies on the six prostate MRI domains and three MedSAM ViT-B encoder adaptation strategies on the three MMWHS cardiac CT stages. Every configuration uses seeds 1, 2, and 3, with 50 epochs per stage. The fixed training and evaluation configuration is in `main.json`.

See the [result report](../../results/20261201/FOUNDATION_MODEL_RESULTS_ZH.md) and [aggregate records](../../results/20261201/aggregate.json).

## Inputs

Use a CUDA PyTorch environment with NumPy, h5py, torchvision, and `segment-anything==1.0`. The run used PyTorch 2.7.1 with CUDA 12.8 and bfloat16 autocast. Install the Segment Anything package into the experiment directory's `vendor` folder or the active environment.

- Place the [official SAM ViT-B initialization](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth) at `weights/a.pth`.
- Place the [official MedSAM ViT-B initialization](https://zenodo.org/records/10689643) at `weights/b.pth`.
- Point `BUNDLE_DATA` to the benchmark data root with the `Domain_Prostate` and `MMWHS` HDF5 files. Filenames, stage order, and split keys are specified in `run.py`.
- Point `REFERENCE_CODE` to the benchmark repository root for the MiB loss implementation.

## Run and aggregate

From a clean experiment directory, create writable `weights`, `cache`, and `tmp` folders. Review the GPU lane IDs and resource settings in `main.json` against the target hardware. Method configurations are paired by seed. D4 uses D3's first-stage anchor and C3 uses C2's. Final test evaluation depends on completion of the corresponding training sequence.

```bash
export BUNDLE_PLAN=main.json
export BUNDLE_DATA=/path/to/benchmark-data
export REFERENCE_CODE=/path/to/benchmark-repository
export XDG_CACHE_HOME="$PWD/cache"
export TORCH_HOME="$PWD/cache"
export TMPDIR="$PWD/tmp"
python - < control.py
python - < metrics.py
```

The job folders contain the evaluation matrices and checkpoint deltas for local analysis. The result package provides cross-seed aggregates.

## Five-seed follow-up

The [five-seed report](../../results/20261201/FOUNDATION_MODEL_FIVE_SEED_RESULTS_ZH.md) and [aggregate metrics](../../results/20261201/aggregate5.json) cover seven original configurations and online EWC. The original three-seed report remains available.

Use `more.json` with the run commands above for seeds 4 and 5. The existing first-stage anchors for seeds 1–5 must be available for the extension configurations. `extension_plan.json` records those configurations. In each EWC lane, run `extra.py` with the selected configuration serialized into `BUNDLE_CONFIG` and the assigned device in `CUDA_VISIBLE_DEVICES`. Execute each training configuration before its paired test. The expansion configurations document the interrupted run.

Use `METRIC_PLAN=completed_plan.json METRIC_OUTPUT=full_metrics.json python - < summary.py` to obtain the completed methods' metrics from the resulting job records. The released JSON retains cross-seed statistics.
