"""Export site-level scores and training curves. Individual cases stay on the data volume."""

from pathlib import Path
from statistics import fmean
import csv
import json
import math
import os

SEEDS = (41, 43, 47, 53, 59)
SITES = range(1, 7)
METHODS = ("ted", "cauaug")
CASES = (3, 3, 8, 4, 8, 5)
SLICES = (126, 72, 158, 100, 254, 320)
TRAIN_SLICES = (301, 168, 345, 166, 582, 704)


def read(path):
    return json.loads(path.read_text())


def write(path, rows):
    temp = path.with_suffix(".partial")
    with temp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


def dice(rows, site, targets):
    """Check the patient order using ground-truth counts and compute two-class macro Dice."""
    assert len(rows) == CASES[site - 1]
    assert sum(r[-1] for r in rows) == SLICES[site - 1] * 256**2
    key = tuple((r[2], r[3]) for r in rows)
    assert targets.setdefault(site, key) == key
    out = []
    for tp, pred, gt, n in rows:
        assert 0 <= tp <= min(pred, gt) and 0 < gt <= n and pred + gt - tp <= n
        fp, fn = pred - tp, gt - tp
        tn = n - tp - fp - fn
        for hits in (tp, tn):
            out.append((2 * hits + 1e-5) / (2 * hits + fp + fn + 1e-5))
    return 100 * fmean(out)


def export(work, archived, future_only=False):
    store = work / "private"
    dst = work / "tables"
    dst.mkdir(exist_ok=True)
    targets = {}
    rows = []
    for method in METHODS:
        for seed in SEEDS:
            old = read(archived / f"{method}_{seed}_test.json")
            new = read(store / f"f_{method}_{seed}.json")
            assert old["method"] == new["method"] == method
            assert old["seed"] == new["seed"] == seed and old["split"] == "test"
            assert new["verified"] == 5
            assert [len(stage) for stage in old["stages"]] == list(SITES)
            assert set(new["initial"]) == {str(i) for i in range(2, 7)}
            assert set(new["future"]) == {f"{t}_{i}" for i in SITES for t in range(1, i)}
            for t in range(7):
                for i in SITES:
                    if t == 0:
                        if i == 1:
                            continue
                        samples = new["initial"][str(i)]
                    elif t < i:
                        samples = new["future"][f"{t}_{i}"]
                    else:
                        samples = old["stages"][t - 1][i - 1]
                    d = dice(samples, i, targets)
                    if t == i and i > 1:
                        assert abs(d - new["diag"][str(i)]) < 1e-9
                    rows.append(
                        dict(method=method, seed=seed, stage=t, site=i, dice_pct=f"{d:.12f}")
                    )
    assert len(rows) == 410
    write(dst / "stage_site.csv", rows)
    if future_only:
        return
    refs = []
    trace = []
    for s in SEEDS:
        for i in range(2, 7):
            ref = read(store / f"r_{i}_{s}.json")
            assert (ref["seed"], ref["site"]) == (s, i)
            assert (store / f"w_{i}_{s}.pt").stat().st_size > 9_000_000
            steps = 50 * math.ceil(TRAIN_SLICES[i - 1] / 4)
            assert ref["steps"] == steps
            hist = ref["history"]
            assert len(hist) == 50
            assert all(math.isfinite(l) and l >= 0 and 0 <= v <= 1 for l, v in hist)
            assert len({round(l, 7) for l, v in hist}) > 1
            pick = max(range(50), key=lambda j: hist[j][1])
            assert ref["epoch"] == pick + 1 and hist[pick][1] == ref["best"]
            d = dice(ref["observations"], i, targets)
            assert d > 0 and abs(d - ref["score"]) < 1e-9
            refs.append(
                dict(
                    seed=s,
                    site=i,
                    selected_epoch=pick + 1,
                    optimizer_steps=steps,
                    independent_dice_pct=f"{d:.12f}",
                )
            )
            for j, (loss, _) in enumerate(hist, 1):
                trace.append(dict(seed=s, site=i, epoch=j, mean_training_loss=f"{loss:.9f}"))
    assert len(refs) == 25 and sum(r["optimizer_steps"] for r in refs) == 123250
    write(dst / "references.csv", refs)
    write(dst / "training.csv", trace)


if __name__ == "__main__":
    export(
        Path(os.environ["RUN_DIR"]),
        Path(os.environ["COUNTS_PATH"]),
        os.environ.get("FUTURE_ONLY") == "1",
    )
