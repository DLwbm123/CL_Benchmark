# Final segmentations in task order

This folder extends [the final-model grids](../final_grids_20261227) and [the original case selection](../qualitative_20261227). Each setting has a reference and nine methods. The arrows show the training order. Each column uses the terminal checkpoint or the corresponding joint model. The selected cases, planes and illustrative seeds are unchanged. No training or aggregate benchmark estimates changed.

| Setting | Seed | Final output | Reused | Added |
| --- | ---: | --- | ---: | ---: |
| Domain-CL | 4 | Six sites after training at site six | 44 | 10 |
| Class-CL | 2 | All seven structures after task three | 9 | 0 |
| Organ-CL | 3 | Four targets with the corresponding heads after task four | 32 | 4 |

## Checks

The additional passes used GEM and GPM at the five remaining sites and DER at four organ targets. The 14 passes covered 3,977 slice predictions. All 99 method and test-set combinations reproduced the archived results to within 1e-7 percentage points. The illustration pipeline also checked the per-class intersection and predicted and reference counts for each selected volume. Run `python -B check.py` to check the public aggregate records, including earlier scores when the two companion folders are present.

## Rendering

Three axial levels and the surface views use the same cardiac CT examination. Colors represent the seven labels. The classes listed next to each row indicate when they were introduced. Every panel shows the joint prediction. The surfaces use the complete 150-slice test volume on the 1 mm isotropic benchmark grid. Marching cubes extracts the 0.5 isosurface of each binary label, with a one-voxel exterior pad removed from the coordinates. The pipeline retains all connected components and smooths vertex normals for shading. All methods share the camera, orthographic scale and lighting. The manuscript view uses an azimuth of −22 degrees and elevation of 11 degrees.

## Reproduction with authorized data

Use the original project environment, checkpoints, data splits and two earlier private inference folders. Set `ROOT_PATH` to the benchmark root, `RESULTS_ROOT` to the checkpoint root, `INITIAL` to the first private folder and `PREVIOUS_SERIES` to the second. Keep the private inputs and outputs outside version control. The public scripts require the original benchmark network definitions.

1. In a fresh private copy, create `state`, `logs`, `reports`, `private`, `plots` and `tmp`. Copy `plan.json` to `state/plan.json`. Configure the allowed GPU indices in `POOL` and use the original PyTorch 2.7.1 environment, including h5py and NumPy. The inference launcher uses three devices meeting its memory check, a 30-minute hard timeout and a 1.8 GB guard. Run `python -B - < src/launch.py` once and check that the three worker exit codes in `state/exit_1.json` are zero.
2. Use `python -B - < src/stream.py > private/data.zip` on a private host. With NumPy, SciPy, scikit-image and Pillow, run `python -B src/surfaces.py` after extracting only `volumes.npz` into `private`. No image or volume from this step is included here.
3. Build `src/raster.cc` with a C++17 compiler using shared-library flags, for example `c++ -O3 -std=c++17 -shared -fPIC src/raster.cc -o tmp/libview.so` on Linux. On macOS use `tmp/libview.dylib`. Run `python -B src/views.py` for the two fixed views. Run `python -B src/draw.py` with ReportLab and pypdf for the three manuscript grids. Arial is used when available. For individual local GLB scenes run `python -B src/export.py`.

Only software, the protocol and aggregate results are included here. Patient-specific data, segmentations, 3D scenes, checkpoint files and manuscript assets stay private.
