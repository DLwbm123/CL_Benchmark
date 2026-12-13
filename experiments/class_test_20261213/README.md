# Class-CL test replay

The first part of this release reports test-set inference from existing stage checkpoints. The [Chinese results](测试集结果.md) describe coverage and exceptions. The [protocol](协议.md) records the comparisons. The initial analysis used only fixed checkpoints. The subsequent training experiment is documented separately below.

## Recompute the published summaries

Run `python -B rebuild.py` from this directory with Python 3.11 or later. The reconstruction uses only the standard library. It reads [aggregate matrices](aggregates.json) and [audit counts and rank sensitivity](verification.json), then produces the report and the following tables.

| Table | Contents |
|---|---|
| [Coverage](tables/coverage.csv) | Available replicas, evaluation failures and training header checks |
| [Seeds](tables/test_seeds.csv) | Metrics for each seed and unnumbered record |
| [Methods](tables/test_summary.csv) | Means and sample SDs, effective n and five-seed flag |
| [Stage cells](tables/stages.csv) | All available cells for seen tasks in each three-stage sequence |
| [Ranks](tables/test_ranks.csv) | Ranks of means, individual seed ranks and leave-one-seed-out ranges |
| [Supplemental checks](tables/supplement_audit.csv) | Differences from the corresponding earlier supplemental evaluation when available |

All tabulated Dice values are on a 0–100 scale. RMA and MPE are ratios. BWTR is the mean relative change expressed in percent. For each seed, A-Dice is the average of d31, d32 and d33. BWTR is 50 times the sum of (d31/d11 − 1) and (d32/d22 − 1). RMA is the mean of d22 and d33 divided separately by the corresponding independent-task scores for the same training seed and split. The standalone checkpoints supply those denominators. MPE is the net relative growth of model parameters over two transitions. It cannot measure replay volume or storage for all auxiliary buffers.

The task files share nine held-out patients. Each task contains 900 slices. Local scores use task-conditioned channels, the archived remapping of previous classes to background, and per-volume overlap. The separate whole-heart file contains 1,350 slices from the same nine cases. WCD averages over eight channels including background within each slice and includes true empty matches. Foreground averages seven whole-volume structure scores across the same nine patients. A global foreground score, a local task score and WCD answer different questions.

Higher is better for each of the four ranked metrics. They are ranked using unrounded means with average ranks for ties. The base ranking requires all five original replicas. The second ranking includes the five previously repaired LwF runs. Non-finite original states and missing stages remain explicit. The partially labelled joint run is a diagnostic, ineligible as a fully supervised reference. Replay runs with five numbered unbiased-loss configurations use those paths for the fixed comparison. Available ordinary-loss alternatives are listed separately. An unnumbered directory has no five-seed estimate. A training option or replay size can differ between historical configurations, so these are comparisons of recorded systems.

The sensitivity analysis uses one coupled patient index across all tasks, methods and seeds. It enumerates all 3,125 ordered five-seed resamples, then separately draws 20,000 paired resamples over cases and training seeds using NumPy with seed 20261213. The interval is a descriptive percentile range for the difference between the two highest original mean A-Dice scores. Tied resampled winners divide first-place credit equally. Small-sample sensitivity is conditional on this benchmark.

## Controlled replay

Raw data, model weights, identifiers, patient-level outputs, private manuscript values and local server details are excluded. The following steps require authorized access to those frozen inputs.

1. Copy `src/` to a fresh working directory on a protected data volume. The run directory must be separate from the release. Use the archived PyTorch 2.7.1 and CUDA 12.8 environment with h5py, NumPy and the benchmark dependencies. Add the private working directory's `src/` to PYTHONPATH. Use Python with bytecode writing disabled. Put all caches, scratch space and logs inside the protected run directory.
2. Set ROOT_PATH to the controlled benchmark root. The expected inputs are the four HDF5 files under `data/MMWHS`, the historical project code at `experiments/20261026/code`, and the historical `results/seq-mmwhs` tree under the parent of ROOT_PATH. The normal and ml- directories contain the fixed stage files. Repaired LwF requires the preserved stage 2 and 3 states under `experiments/20261212_four/weights`. The additional adapters use the original runs, their full medical-cl-v1 checkpoints, the fixed class embeddings and the five ConUSEG directories. Native comparisons use the original inputs of the foundation-model study of December 1 and patient study of December 10, including each frozen sequence plan, delta or full weights and prior evaluation summaries.
3. Set DEVICE_INDEX and DEVICE_UUID to the same physical device and use that UUID for CUDA_VISIBLE_DEVICES. Use PCI bus ordering, OMP and MKL thread limits of two and CUBLAS_WORKSPACE_CONFIG set to `:4096:8`. Set BLOCK to 01 and ENTRY to evaluate and run `python -B -u - < src/guard.py`. For the next block use 02 and additions. Run blocks serially. The controller checks memory, volume capacity and allocated space. The directory lock, 22-hour shared clock and 8 GB conservative stop apply across restarts. The main inference reads only the three explicit test datasets and the whole-heart test dataset. FP32 batches of 12 are used for the primary comparisons. Previously trained native MedSAM and patient-stream controls retain their original numerical conventions, including automatic bfloat16 casting for the encoder study.
4. Run `python -B - < src/verify.py` in the protected workspace to validate the reduced cells against per-case counts. Rebuild a release using `python -B - < src/package.py` in the same workspace. Copy only aggregates.json and verification.json from its export folder to the separate report directory. Rebuild with the command above. The case-level resampling analysis cannot be independently regenerated from the aggregate matrices alone.

The [scoring code](src/core.py) preserves the original controller path for DAN and computes the head-matched variant separately. The PNN background mask keeps a singleton channel dimension so that images in a batch never mix. It is checked against the single-image implementation. Additional methods and the two native whole-heart tracks are excluded from the fixed original ranking. Scores from different training protocols should be interpreted within their own groups.

## Follow-up audit and paired GPM experiment

The original comparison is fixed. [Archive audit](GPM异常核查.md), [paired GPM results](GPM配对重训.md) and the [scope analysis](GPM保护范围与选参.md) are separate analyses. The training protocol was fixed in [the addendum](增补协议.md) after the low archived scores had been observed. These nine cases had previously been scored, so this is an exploratory diagnostic on the same test cohort. We report both loss settings and do not pick one to replace the archive.

Run `python -B diagnostics.py` after the reconstruction above. It uses [archive aggregates](inventory.json), [medical classifier checks](classifiers.json) and [training and paired aggregates](pairs.json). The two reports, the [paired figure](paired.svg), the [organ heatmap](retention.svg) and the eight additional CSV tables can be regenerated without PyTorch. Other archived variants and partial sequences do not enter the original five-seed ranking.

| Question | Evidence |
|---|---|
| Which tasks were retained? | [Stage and foreground results](tables/retention.csv), [classifier metadata](tables/classifier_checks.csv) |
| What differs between the historical runs? | [Training settings](tables/config_audit.csv), [additional archives](tables/other_archives.csv) |
| How different were the two paired runs? | [Per-seed results](tables/paired_seeds.csv), [paired contrasts](tables/paired_differences.csv) |
| Did the runs finish as planned? | [Training stages](tables/training.csv), [projection diagnostics](tables/subspaces.csv) |

To reproduce the additional checks with authorized data, use the same environment and controller as above. Scripts that do not require a GPU can be run on CPU with CUDA_VISIBLE_DEVICES empty. The order below lists dependencies. The same protected work directory holds all blocks.

1. Use the CPU checks in inspect_runs.py, projector.py and selection_check.py. The first inventories all conventional stage files. The others check a synthetic training step, the ordering of all 19 convolution inputs, the covariance calculation, and GSS gradient semantics. Run classifiers.py after supplementary checkpoint inference. The recorded input-channel names follow the label generator, with LA preceding LV.
2. Run spares.py under guard.py as block 03 to inspect the remaining archived runs and replay one GPM seed image by image. Run retention.py on CPU after the fixed inference and this block. Keep the 22 auxiliary configurations and the one-image check outside the fixed result set. The outputs for diagnostics are state/inventory.json and state/classifiers.json.
3. Block 04 runs paired_train.py from scratch. Use the UUID of one physical GPU, set REQUIRE_MB to 22500 and enable the same per-run scratch and cache locations for all blocks. Only training arrays are loaded. Use five seeds, the default single-head GPM backbone, BF16 convolution autocasting and FP32 parameters, loss and projected gradients. For each seed, the first stage is shared, and the later stages use identical sample permutations and projection sample indices in the CE and UCE branches. The UCE branch changes the supervised objective starting at stage two. The UCE loss alone does not implement the other parts of MiB.
4. After all 25 training stages complete, use paired_eval.py as block 05 to strictly load the final stage files and compute the paired outputs. The inference uses the same frozen test endpoint as the archive and same-seed standalone RMA denominators. The case-by-seed sensitivity analysis preserves the pairing across branches. It requires private counts, which are excluded from this release. The output for the public diagnostic reconstruction is state/pairs.json.

Training lasts 150 epochs per stage with SGD, batch size 8 and an initial step size of 0.008 halved after epoch 80. Stage boundaries keep the additional feature pass in training mode to preserve BN behavior. Projection construction keeps the original valid-window and zero-column convention, and uses ordered symmetric eigendecomposition of the centered covariance. This is a controlled reimplementation. The frozen archive has different random sample ordering and numerical history. Only the paired contrast isolates the loss setting within this reimplementation. All outputs from incomplete or non-finite historical variants remain marked as such.

## Protection scope and validation selection

The [scope report](GPM保护范围与选参.md) presents all four five-seed comparisons. [The initial protocol](保护范围与验证集调参协议.md) defined a validation guard. [The amended criterion](范围确认与选项变更.md) was recorded after reviewing validation seeds 1–3. The research decision was to use the highest mean local validation A-Dice. This selects **O**. It did not meet the original new-task guard, which would have kept **F**. The remaining nine proposed searches were canceled before they started. The two decisions are saved separately in [the original rule applied to four settings](search.json) and [the selected setting](preference.json). Neither validation seeds 4 and 5 nor the comparative test scores determined the change. F had already been scored as part of the paired experiment.

Run `python -B protection_report.py` after the preceding reconstructions. The calculation uses the two decision files, [early validation readout](early_validation.json), [test aggregates](heldout.json) and [transition aggregates](transitions.json) along with the paired and archived summaries. The [scope plot](scope.svg) and foreground heatmap are regenerated as well. Re-trained rows stay separate from the base ranking.

| Output | Unit of analysis |
|---|---|
| [Validation log](tables/validation_seeds.csv) | Selection on seeds 1–3 and confirmation on 4–5 |
| [Training](tables/scope_training.csv) and [ranks](tables/scope_subspaces.csv) | Each added training stage and the basis used in that stage |
| [Test results](tables/scope_test.csv) and [structures](tables/scope_structures.csv) | Five replicas per setting and per-structure means |
| [Paired differences](tables/scope_pairs.csv) | Within-seed contrasts and sensitivity to patient and seed resampling |
| [Validation transitions](tables/validation_transitions.csv) | Earlier and later features and classifiers crossed on the same validation images |

**E** protects ten encoder and bridge convolutions. **F** also protects the nine decoder convolutions and reuses the paired UCE run. **A** adds all eight output rows. **O** adds only previously learned foreground rows. These four use an initial energy threshold of 0.970 and the project's centered construction. The protected classification rows for O are 1–3 in stage two and 1–5 in stage three. Projection allows updates in the orthogonal complement. The rest of the output layer and BN remain trainable. Additional options in the source are retained to document the original protocol. There are no experimental scores for those options.

### Reproduce the additional checks

Keep the same device, controller, environment, starting clock and storage guard. Use the dependencies and file structure specified for the paired experiment.

1. Run verify_protection.py on CPU. Its checks cover the projection rules, channel masks, channels-last layout and original validation guard. An [early CPU check](验证集提前核查.md) used the first three completed training seeds in both loss arms. Reproduce it using early_validation.py after the corresponding training stages. The six CPU records stay outside model selection.
2. After block 05, run screen.py as block 06. Each replica starts from its exact shared first-stage checkpoint. Only training slices contribute to gradient updates and feature bases. Each validation task has two volumes. The labeled foreground guard uses only that task's annotated foreground under eight-channel competition.
3. Once state/validation_scores.json contains the 12 fixed-setting records for seeds 1–3, run lock_scope.py from the same working directory while seeds 4–5 are being trained, before any optional search starts. It stores the revised decision and disables both optional search groups. The screen finishes the four scheduled comparisons. It saves the outcome under the original guard for transparency and only then reads validation scores for the remaining two seeds. See src/search_spec.py for the original rules.
4. Run protected_readout.py as block 07. F reuses the paired test records. The other settings reuse only the common first stage. Crossed resampling uses the same patients and seeds in each pair. Private counts needed for new draws remain on protected storage.
5. Finally run transitions.py as block 08 following the [feature and classifier check](分类层与上游诊断协议.md). Combine earlier and later features with either classifier on validation volumes. Score the previously learned foreground classes using eight competing channels. Average per-class volume Dice over patients and then over old structures. This differs from the task-weighted foreground guard. Average the two possible orders of replacement to decompose the score change. Mixing components can disrupt their co-adaptation, so the decomposition is descriptive.
6. Export only the aggregate files from state named above. The test cohort was previously scored for the archived checkpoints. The scope comparisons received additional training effort, the selection rule was changed after validation, and the validation sample is small.
