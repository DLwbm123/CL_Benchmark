# Reproducing the foreground weighting comparison

## Public results

Run `python -B recompute.py` in this directory with Python 3.10 or later. No GPU or external package is needed for this step. The script checks the validation decision against the locked record and rebuilds six CSV files. It recalculates each test metric from the six by six matrix, initial model scores and the five seed-specific rows of independent references in `src/worker.py`. Rows in `results/test.json` with foreground weight 1 come from the [previous fixed-schedule study](../domain_protocol_20261224/). The only added field in those configurations is `fg=1`.

- `development.csv` compares both development seeds, using all 17 validation patients.
- `seeds.csv` and `summary.csv` give seed values and means with sample SD. For each method the selected row is identified explicitly.
- `sites.csv` gives Dice at acquisition, after site five for previously seen sites, and after site six.
- `errors.csv` shows foreground Dice, recall, false positive volume as a percentage of reference volume and the ratio of predicted to reference volume. Each quantity is calculated per patient and then averaged across patients within each site, across relevant sites and across seeds.
- `paired.csv` gives mean changes, their sample SD and percentile intervals. The seed differences are recomputed publicly. The interval endpoints and foreground error summaries are retained as aggregates from `audit.py`, which needs authorized case counts.

## One change in the training objective

Both methods use ResUNet32 with 256 × 256 slices, SGD without momentum or weight decay, batch size 8 including a shorter last batch, and the last checkpoint after 150 epochs per site. The learning rate is 0.008 for the first 80 epochs and 0.004 for the next 70. Training takes 42,750 updates across BIDMC, HK, ISBI, UCL, ISBI 1.5 T and I2CVB. The six locations have a combined 68 training patients, 17 validation patients and 31 test patients. The forward pass uses BF16 in training. Parameters and inference use FP32.

The candidate changes the weights in supervised cross-entropy from [1, 1] to [1, 8] for background and foreground from site one onward. The sum of weighted losses is divided by the sum of target pixel weights in the batch. All other settings follow each method's prior fixed-schedule run. Both methods use per-slice min–max scaling and estimate batch normalization statistics per slice at inference. TED clips scaled intensities to [0.001, 0.99]. CauAug retains its cross-kernel transform, with evaluation inputs fixed across stages for each seed. Validation uses transform seed 17. Test transformations use the corresponding training seed. Distillation starts at the second site with coefficient 0.01 for TED and 0.001 for CauAug.

## Decision and measurements

The weight of eight was motivated by an earlier short-schedule development comparison. The test cohort has been used in previous studies. The code locks each method independently using only validation seeds 17 and 23. The candidate must improve final A-Dice on both seeds, improve it by at least two percentage points on average and reduce mean acquisition by at most three points. Stage diagnostics do not affect the decision. Each accepted setting is trained from initialization on seeds 1–5. If the candidate fails, the original five control runs stand. The released comparisons give the outcome of this single change for the two methods.

Foreground Dice is computed per three-dimensional case. Each site contributes equally after averaging its cases. Acquisition is the mean of the diagonal and final A-Dice is the mean of the last row. The last-site change compares the first five sites before and after learning the sixth. BWTR averages relative changes over old sites with positive Dice at acquisition. RMA uses sites two through six and their seed-specific independent references. E-FWT averages the 15 future-site changes from the initialized model. Paired intervals use 20,000 bootstrap draws (NumPy seed 20261212), resampling seeds and patients within each fixed site with common draws for the two conditions. They describe the same site order and split.

## Authorized training environment

The archived training code targets the private environment described in the [preceding study](../domain_protocol_20261224/REPRODUCTION.md). The reference versions are Python 3.12, PyTorch 2.7.1 with CUDA 12.8, cuDNN 9.7.1, NumPy 1.26.4 and h5py 3.16.0. The project root in `ROOT_PATH` contains the prepared site data, backbone implementation, pinned upstream checkouts and the previous experiment in `experiments/20261223_03`, including control matrices, counts and locked settings. These private inputs are needed to train and audit models.

Create a separate `experiments/20261225_01` directory within a fresh authorized workspace. Copy `src` and create empty `state`, `logs`, `results`, `weights`, `private`, `tmp` and `cache` directories there. Use that directory as the working directory, put its `src` on `PYTHONPATH`, set `DEVICE_INDEX=4` and set both `CUDA_VISIBLE_DEVICES` and `DEVICE_UUID` to the reserved device UUID. Set the cache and temporary directories to the workspace. Record the Unix start time in `state/start` once and run `python -B -u - < src/controller.py` with a 23.5-hour outer timeout measured from that timestamp. The controller checks available storage, verifies input conditions, saves completed stages and enforces the same time budget across restarts. A complete run ends with `state/16.done`. Run `audit.py` from that environment to verify the stored counts and generate the aggregate diagnostics. The case-level data and model weights remain restricted.
