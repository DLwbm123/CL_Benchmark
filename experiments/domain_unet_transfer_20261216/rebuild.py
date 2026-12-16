"""Rebuild the domain-transfer estimates from public aggregate scores.

Execute from this directory with python3 -B - < rebuild.py. No data volumes,
networks, checkpoints, third-party packages, or device access are needed.
"""

import csv
import math
import statistics
from pathlib import Path

ROOT = Path("tables")
SEEDS = (41, 43, 47, 53, 59)
METHODS = ("ted", "cauaug")
SITES = range(1, 7)
METRICS = (
    "A_Dice_pct",
    "BWTR_pct",
    "RMA",
    "E_FWT_pp",
    "acquisition_pct",
    "future_pct",
    "untrained_weighted_pct",
)
PAIRS = [(t, i) for t in SITES for i in SITES if t < i]


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def output(name, data):
    path = ROOT / name
    formatted = [
        {k: f"{v:.10f}" if isinstance(v, float) else str(v) for k, v in row.items()} for row in data
    ]
    if path.is_file():
        original = rows(name)
        assert len(original) == len(formatted)
        for old, new in zip(original, formatted):
            assert set(old) == set(new)
            for k in new:
                if k in {"method", "seed"}:
                    assert old[k] == new[k]
                else:
                    assert abs(float(old[k]) - float(new[k])) < 1e-8, (name, k)
    else:
        with path.open("x", newline="") as f:
            out = csv.DictWriter(f, fieldnames=list(formatted[0]), lineterminator="\n")
            out.writeheader()
            out.writerows(formatted)


def references():
    data = {}
    steps = 0
    train_n = (301, 168, 345, 166, 582, 704)
    for row in rows("references.csv"):
        s, i = int(row["seed"]), int(row["site"])
        assert 1 <= int(row["selected_epoch"]) <= 50
        assert int(row["optimizer_steps"]) == 50 * math.ceil(train_n[i - 1] / 4)
        steps += int(row["optimizer_steps"])
        assert (s, i) not in data
        data[s, i] = float(row["independent_dice_pct"])
        assert 0 < data[s, i] <= 100
    assert set(data) == {(s, i) for s in SEEDS for i in range(2, 7)}
    assert steps == 123250
    return data


def matrices():
    scores = {}
    for row in rows("stage_site.csv"):
        key = (row["method"], int(row["seed"]), int(row["stage"]), int(row["site"]))
        assert key not in scores
        scores[key] = float(row["dice_pct"])
        assert 0 <= scores[key] <= 100
    assert set(scores) == {
        (m, s, t, i)
        for m in METHODS
        for s in SEEDS
        for t in range(7)
        for i in SITES
        if t > 0 or i > 1
    }
    return scores


def collect(method, seed, scores, refs):
    def d(t, i):
        return scores[method, seed, t, i]

    avg = statistics.fmean
    initial = avg(d(i, i) for i in SITES)
    final = avg(d(6, i) for i in SITES)
    bwtr = avg(100 * (d(6, i) - d(i, i)) / d(i, i) for i in range(1, 6))
    rma = avg(d(i, i) / refs[seed, i] for i in range(2, 7))
    future = avg(d(t, i) for t, i in PAIRS)
    base = avg(d(0, i) for t, i in PAIRS)
    efwt = avg(d(t, i) - d(0, i) for t, i in PAIRS)
    assert len(PAIRS) == 15 and abs(future - base - efwt) < 1e-9
    return dict(
        method=method,
        seed=seed,
        A_Dice_pct=final,
        BWTR_pct=bwtr,
        RMA=rma,
        E_FWT_pp=efwt,
        acquisition_pct=initial,
        future_pct=future,
        untrained_weighted_pct=base,
    )


def main():
    scores, refs = matrices(), references()
    per_seed, aggregate = [], []
    for m in METHODS:
        runs = [collect(m, s, scores, refs) for s in SEEDS]
        per_seed.extend(runs)
        row = dict(method=m)
        for metric in METRICS:
            values = [x[metric] for x in runs]
            row[metric + "_mean"] = statistics.fmean(values)
            row[metric + "_sd"] = statistics.stdev(values)
        aggregate.append(row)
        print(
            m,
            "  ".join(
                f"{name} {row[name + '_mean']:.{n}f} +/- {row[name + '_sd']:.{n}f}"
                for name, n in zip(METRICS, (2, 2, 3, 2))
            ),
        )
    output("seeds.csv", per_seed)
    output("summary.csv", aggregate)


if __name__ == "__main__":
    main()
