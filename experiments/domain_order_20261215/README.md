# Sensitivity to task order on six prostate MRI sites

We held seed 1 fixed and changed the order of the same six sites. Each of
three methods was evaluated on the same ten orders. A pair of rows in
the design table contains a sequence and its reverse. Every site occurs
in each position once or twice. The construction also covers every
directed pair of consecutive sites once or twice and balances precedence
for every pair of sites. `src/design.py` enumerates the feasible designs
from two prespecified anchor pairs without reading model outputs.

## Inspect the evidence

- [Protocol in Chinese](协议.md) and [analysis in Chinese](结果.md)
- [Order assignments](tables/design.csv) and [stream scores](tables/scores.csv)
- [Dispersion](tables/dispersion.csv), [paired differences](tables/paired.csv)
  and [sensitivity to omitting each pair of orders](tables/pair_omission.csv)
- [Distributions](figures/orders.pdf) and [per-order results](figures/permutations.pdf)

### Offline reproduction

From this directory, run `python3 -B rebuild.py`. No GPU, patient data or
network connection is needed. Python 3.10 or newer and ReportLab are
sufficient where Arial is installed in the macOS supplemental font
directory. Install Matplotlib for the DejaVu Sans fallback elsewhere.
The numeric analysis in `src/report.py` uses the standard library only.

The script reads the two files in `summary/`, checks the design, computes
all results and generates the two vector figures. Rows of the matrices
index training stage. Their columns always use the physical site numbers
in order 1 through 6. For each sequence the acquisition score is read
from the column of the site actually introduced at that stage. The final
score averages the six sites equally. BWT is final minus acquisition in
percentage points on the first five sites. BWTR first divides each of
these differences by the corresponding acquisition score, then averages
and multiplies by 100. SD is the sample standard deviation across the
ten fixed-seed sequences. A smaller SD denotes less variation with order.
With one seed this design does not measure between-seed uncertainty.

The `legacy` channel averages foreground and background Dice within each
case and then averages patients within a site. The `case` channel uses
foreground only. Each stream appears once per channel. They are paired
readouts of the same trained model. No ranks or orders were selected by
test performance. Leaving out a pair of reversed orders is a descriptive
sensitivity check on these ten orders. The design does not support
independent sampling assumptions over all 720 permutations.

### Training provenance

The GPU source under `src/` records the path used to produce the published
aggregates. It is separate from the CPU reproduction command. The GPU run
depends on the authorized preprocessed HDF5 splits, a compatible CUDA
environment with PyTorch 2.7.1, NumPy and h5py, the ResUNet32 backbone,
and two previously fitted streams per method. The symbols in
`src/common.py` refer to a project data root and a snapshot of the training
code. That environment and the previous weights are external inputs.

- `qualify.py` checks training behavior before the run. `engine.py` fixes the
  sampler, optimizer, rehearsal rule and online Fisher approximation.
- `train.py` fits orders A and D through J. B and C use the same training
  implementation and the same seed from the earlier two-order study.
  The historical default stream used a different implementation. A was
  fitted again. Online EWC shares the identical first SGD fit before
  estimating Fisher information.
- `evaluate.py` checks the full schedule and reads every stage once using
  the held-out test sets. `reduce.py` validates agreement on the reused
  sequences and exports site-level scores and run accounting.
- `launch.py` and `guard.py` enforce the single-device runtime and storage
  limits. The preparation, training, evaluation and reduction phases
  share the original clock.

The release excludes scans, masks, per-patient measurements, individual
identifiers, training weights, runtime environment files and private logs.
