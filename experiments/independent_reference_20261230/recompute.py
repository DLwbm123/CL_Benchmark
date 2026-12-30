"""Recompute paired plasticity scores from task-level, foreground Dice percentages.

Run with Python 3.9+ from any directory. Place this file alongside inputs/ and
results/. No training, checkpoint selection or model inference is performed.
The only replacement is the independent-training reference, shared by methods
within a scenario, task and seed. All means give equal weight to eligible tasks
within each seed, then equal weight to seeds. SD denotes sample SD across seeds.
"""
import csv
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
SEEDS = (1, 2, 3, 4, 5)
# The first task is excluded by definition. IDs are one-based in the source data.
TASKS = {
    "domain": {2: "HK", 3: "ISBI", 4: "UCL", 5: "ISBI 1.5", 6: "I2CVB"},
    "organ": {2: "UCL", 3: "LiTS", 4: "FeTS"},
}
UCL = {"domain": 4, "organ": 2}
REPLAY = ("ER", "GSS", "GEM", "A-GEM", "DER", "FDR")
COMMON = ("Sequential", "Online EWC", "SI", "LwF", "ER", "GSS", "GEM", "A-GEM", "DER")
METHODS = {
    "domain": COMMON + ("DER++", "FDR", "GPM", "PNN", "DAN", "S3R", "TED", "CauAug"),
    "organ": COMMON + ("FDR", "GPM", "PNN", "DAN", "CIT", "CLIP-CIS", "EWF", "CLNet"),
}


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"Missing or duplicate headers: {path.name}")
        return list(reader)


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def score(x, *, denominator=False):
    x = float(x)
    if not 0 <= x <= 100 or (denominator and x == 0):
        raise ValueError(f"Invalid Dice percentage: {x!r}")
    return x


def key(row):
    s, task, seed = row["scenario"], int(row["task"]), int(row["seed"])
    if s not in TASKS or task not in TASKS[s] or seed not in SEEDS:
        raise ValueError(f"Unexpected key: {(s, task, seed)}")
    return s, task, seed


def acquisitions(rows):
    acq, old = {}, {}
    for row in rows:
        k, m = key(row), row["method"]
        if m not in METHODS[k[0]] or (k, m) in acq:
            raise ValueError(f"Unexpected or duplicate acquisition: {(k, m)}")
        acq[k, m] = score(row["acquisition"])
        ref = score(row["independent"], denominator=True)
        if old.setdefault(k, ref) != ref:
            raise ValueError(f"Old reference inconsistent across methods: {k}")
    expected = {((s, t, i), m) for s in TASKS for t in TASKS[s] for i in SEEDS for m in METHODS[s]}
    if set(acq) != expected:
        raise ValueError(f"Incomplete acquisitions, missing {len(expected - set(acq))} entries")
    return acq, old


def references(rows, old):
    val, new = {}, {}
    for row in rows:
        k = key(row)
        if k in new:
            raise ValueError(f"Duplicate independent score: {k}")
        val[k] = score(row["val_dice"])
        new[k] = score(row["test_dice"], denominator=True)
    if set(new) != set(old):
        raise ValueError(f"Missing independent scores: {sorted(set(old) - set(new))}")
    return val, new


def check_ratio(a, r):
    value = a / r
    if not math.isfinite(value):
        raise ValueError("Non-finite acquisition/reference ratio")
    return value


def seed_scores(s, m, i, acq, refs, lowest):
    tasks = TASKS[s]
    a = {t: acq[(s, t, i), m] for t in tasks}
    out = {"acquisition": mean(a.values())}
    for label, data in refs.items():
        ref = {t: data[s, t, i] for t in tasks}
        ratios = {t: check_ratio(a[t], ref[t]) for t in tasks}
        out[label + "_reference"] = mean(ref.values())
        out[label + "_rma"] = mean(ratios.values())
        out[label + "_gap_pp"] = mean(a[t] - ref[t] for t in tasks)
        # Omit the task with the lowest across-seed reference under this protocol.
        omit = lowest[s, label]
        out[label + "_omit_low_rma"] = mean(ratios[t] for t in tasks if t != omit)
        # The UCL sensitivity excludes the same task in both protocols.
        other = [t for t in tasks if t != UCL[s]]
        out[label + "_without_ucl_rma"] = mean(ratios[t] for t in other)
        out[label + "_without_ucl_gap_pp"] = mean(a[t] - ref[t] for t in other)
    out["delta_rma"] = out["new_rma"] - out["old_rma"]
    out["delta_gap_pp"] = out["new_gap_pp"] - out["old_gap_pp"]
    return out


def summarize(row, name, values):
    series = list(values)
    if len(series) != len(SEEDS):
        raise ValueError(f"Expected five seeds for {name}")
    row[name + "_mean"] = mean(series)
    row[name + "_sd"] = stdev(series)


def site_rows(refs, val, lowest):
    rows = []
    for s, tasks in TASKS.items():
        for t, name in tasks.items():
            row = {"scenario": s, "task": t, "site": name}
            for label, data in refs.items():
                summarize(row, label + "_reference", (data[s, t, i] for i in SEEDS))
                row[label + "_lowest"] = int(t == lowest[s, label])
            summarize(row, "delta_pp", (refs["new"][s, t, i] - refs["old"][s, t, i] for i in SEEDS))
            summarize(row, "new_validation", (val[s, t, i] for i in SEEDS))
            rows.append(row)
    return rows


def method_rows(metrics, lowest):
    rows = []
    for s, methods in METHODS.items():
        scenario_rows = []
        for m in methods:
            group = [metrics[s, m, i] for i in SEEDS]
            row = {"scenario": s, "method": m}
            for name in group[0]:
                summarize(row, name, (r[name] for r in group))
            for label in ("old", "new"):
                row[label + "_rma_gt1_seeds"] = sum(r[label + "_rma"] > 1 for r in group)
                row[label + "_omit_low_task"] = lowest[s, label]
            scenario_rows.append(row)
        # Competition ranks (1, 2, 2, 4) use unrounded five-seed means within a scenario.
        for label in ("old", "new"):
            field = label + "_rma_mean"
            for r in scenario_rows:
                r[label + "_rma_rank"] = 1 + sum(q[field] > r[field] for q in scenario_rows)
        for r in scenario_rows:
            r["rank_gain"] = r["old_rma_rank"] - r["new_rma_rank"]
        rows.extend(scenario_rows)
    return rows


def replay_rows(metrics):
    rows = []
    for m in REPLAY:
        for scope in ("all", "without_ucl"):
            row = {"method": m, "scope": scope}
            for label in ("old", "new"):
                for metric in ("gap_pp", "rma"):
                    key_name = label + ("_" if scope == "all" else "_without_ucl_") + metric
                    d, o = ([metrics[s, m, i][key_name] for i in SEEDS] for s in ("domain", "organ"))
                    diffs = [x - y for x, y in zip(d, o)]
                    summarize(row, label + "_domain_" + metric, d)
                    summarize(row, label + "_organ_" + metric, o)
                    field = label + "_domain_minus_organ_" + metric
                    summarize(row, field, diffs)
                    row[field + "_positive_seeds"] = sum(v > 0 for v in diffs)
                    row[field + "_direction"] = "domain" if mean(diffs) > 0 else (
                        "organ" if mean(diffs) < 0 else "tie")
            rows.append(row)
    return rows


def compute(acquisition_rows, reference_rows):
    acq, old = acquisitions(acquisition_rows)
    val, new = references(reference_rows, old)
    refs = {"old": old, "new": new}
    lowest = {}
    for s, tasks in TASKS.items():
        for label, data in refs.items():
            lowest[s, label] = min(tasks, key=lambda t: (mean(data[s, t, i] for i in SEEDS), t))
    metrics = {(s, m, i): seed_scores(s, m, i, acq, refs, lowest)
               for s in TASKS for m in METHODS[s] for i in SEEDS}
    seed_rows = [{"scenario": s, "method": m, "seed": i, **values}
                 for (s, m, i), values in metrics.items()]
    return {
        "method_summary.csv": method_rows(metrics, lowest),
        "seed_metrics.csv": seed_rows,
        "site_summary.csv": site_rows(refs, val, lowest),
        "gap_sensitivity.csv": replay_rows(metrics),
    }


def main():
    out = ROOT / "results"
    tables = compute(read_rows(ROOT / "inputs" / "acquisition.csv"), read_rows(out / "reference.csv"))
    for name, records in tables.items():
        write_rows(out / name, records)
    for s in TASKS:
        grouped = [r for r in tables["method_summary.csv"] if r["scenario"] == s]
        for label in ("old", "new"):
            above = sum(r[label + "_rma_mean"] > 1 for r in grouped)
            print(f"{s} {label}: {above}/{len(grouped)} methods with mean RMA > 1")


if __name__ == "__main__":
    main()
