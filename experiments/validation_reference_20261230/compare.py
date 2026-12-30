"""Recompute RMA using validation-selected independent training references.

Run with Python 3.10 or newer. Inputs and output paths are relative to this
file. All Dice scores are percentages. For each task we use the same recipe
for all seeds and methods. Checkpoint selection is upstream of this utility.
"""
import csv
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
SEEDS = (1, 2, 3, 4, 5)
RECIPES = ("A", "B")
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
KEYS = tuple((s, t, i) for s in TASKS for t in TASKS[s] for i in SEEDS)
LABELS = ("old", "weighted", "a_best", "b_best", "selected_last", "selected_best")
SCOPES = ("all", "without_ucl")
ZERO_FIELDS = ("reference", "scenario", "task", "site", "seed", "reason")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"Missing or duplicate columns in {path.name}")
        return list(reader)


def dice(x):
    v = float(x)
    if not 0 <= v <= 100:
        raise ValueError(f"Invalid Dice percentage {x!r}")
    return v


def indexed(rows, extra=None):
    """Check keys and coverage before evaluating any scores."""
    result = {}
    expected = set()
    for s, t, i in KEYS:
        options = RECIPES if extra == "recipe" else METHODS[s] if extra == "method" else (None,)
        expected.update((s, t, i, opt) if extra else (s, t, i) for opt in options)
    for row in rows:
        key = (row["scenario"], int(row["task"]), int(row["seed"]))
        if extra:
            key += (row[extra],)
        if key not in expected or key in result:
            raise ValueError(f"Unexpected or duplicate entry {key}")
        result[key] = row
    if expected != result.keys():
        raise ValueError(f"Missing {len(expected - result.keys())} entries: {sorted(expected - result.keys())[:3]}")
    return result


def summarize(row, field, series):
    values = list(series)
    if len(values) != len(SEEDS):
        raise ValueError("Every summary requires all five seeds")
    # No silent exclusions: missing one ratio suppresses its aggregate.
    ok = None not in values
    row[field + "_mean"] = mean(values) if ok else None
    row[field + "_sd"] = stdev(values) if ok else None


def choose(validation):
    """Only the best validation Dice per (scenario, task, seed, recipe) enter."""
    selected, report = {}, []
    for s, tasks in TASKS.items():
        for t, name in tasks.items():
            row = dict(scenario=s, task=t, site=name)
            for recipe in RECIPES:
                summarize(row, recipe + "_validation", (dice(validation[s, t, i, recipe]) for i in SEEDS))
            # Use the same unrounded means and tie rule as the training controller.
            selected[s, t] = "B" if row["B_validation_mean"] > row["A_validation_mean"] else "A"
            row["selected_recipe"] = selected[s, t]
            report.append(row)
    return selected, report


def references(acquisition_rows, weighted_rows, endpoint_rows):
    endpoints = indexed(endpoint_rows, "recipe")
    selected, selection = choose({key: row["best_val"] for key, row in endpoints.items()})
    archive = indexed(acquisition_rows, "method")
    previous = indexed(weighted_rows)
    acquisition = {key: dice(row["acquisition"]) for key, row in archive.items()}
    refs, details, zeros = {}, [], []
    for k in KEYS:
        s, t, i = k
        choice = selected[s, t]
        old = {dice(archive[k + (m,)]["independent"]) for m in METHODS[s]}
        if len(old) != 1:
            raise ValueError(f"Historical references differ across methods at {k}")
        row = dict(scenario=s, task=t, site=TASKS[s][t], seed=i, selected_recipe=choice)
        values = {"old": old.pop(), "weighted": dice(previous[k]["test_dice"])}
        for recipe in RECIPES:
            item = endpoints[k + (recipe,)]
            epoch = int(item["best_epoch"])
            best_val, last_val = dice(item["best_val"]), dice(item["last_val"])
            if not 1 <= epoch <= 150 or best_val < last_val:
                raise ValueError(f"Invalid validation endpoint at {k} for {recipe}")
            best, last = dice(item["best_test"]), dice(item["last_test"])
            row[recipe + "_epoch"] = epoch
            row[recipe + "_best_val"] = best_val
            row[recipe + "_last_val"] = last_val
            row[recipe + "_last_test"] = last
            values[recipe.lower() + "_best"] = best
            values[recipe.lower() + "_last"] = last
            if recipe == choice:
                row["selected_epoch"] = epoch
                row["selected_val"] = best_val
                values.update(selected_last=last, selected_best=best)
        refs[k] = values
        for label in LABELS:
            row[label] = values[label]
            if values[label] == 0:
                zeros.append(dict(reference=label, scenario=s, task=t, site=TASKS[s][t],
                                  seed=i, reason="Zero denominator. Affected RMA and ranks are undefined."))
        details.append(row)
    return acquisition, refs, selection, details, zeros


def reference_summary(s, tasks, refs):
    row = {"scenario": s}
    for label in LABELS:
        scores = [mean(refs[s, t, i][label] for t in tasks) for i in SEEDS]
        summarize(row, label + "_reference", scores)
    for recipe in ("a", "b"):
        summarize(row, recipe + "_best_minus_last_pp",
                  (mean(refs[s, t, i][recipe + "_best"] - refs[s, t, i][recipe + "_last"] for t in tasks)
                   for i in SEEDS))
    for label in ("old", "weighted", "selected_last"):
        summarize(row, "selected_best_minus_" + label + "_pp",
                  (mean(refs[s, t, i]["selected_best"] - refs[s, t, i][label] for t in tasks)
                   for i in SEEDS))
    return row


def seed_metrics(s, method, seed, scope, acquisition, refs):
    tasks = [t for t in TASKS[s] if scope == "all" or t != UCL[s]]
    a = [acquisition[s, t, seed, method] for t in tasks]
    row = dict(scenario=s, method=method, seed=seed, scope=scope, acquisition=mean(a))
    for label in LABELS:
        b = [refs[s, t, seed][label] for t in tasks]
        row[label + "_rma"] = None if 0 in b else mean(x / y for x, y in zip(a, b))
        row[label + "_gap_pp"] = mean(x - y for x, y in zip(a, b))
    return row


def method_rows(s, metrics):
    rows = []
    for m in METHODS[s]:
        row = dict(scenario=s, method=m)
        group = [metrics[s, m, i, "all"] for i in SEEDS]
        summarize(row, "acquisition", (r["acquisition"] for r in group))
        for label in LABELS:
            for quantity in ("rma", "gap_pp"):
                key = label + "_" + quantity
                summarize(row, key, (r[key] for r in group))
            field = label + "_rma"
            row[field + "_gt1_seeds"] = (None if row[field + "_mean"] is None else
                                          sum(r[field] > 1 for r in group))
        rows.append(row)
    for label in LABELS:
        field = label + "_rma_mean"
        values = [r[field] for r in rows]
        for r in rows:
            # Rank unrounded means within each stream, with ties sharing a rank.
            r[label + "_rma_rank"] = None if None in values else 1 + sum(v > r[field] for v in values)
    return rows


def rank_summary(row, methods):
    """Ranking summaries use all 17 methods in one scenario."""
    fields = {mode: [m[mode + "_rma_mean"] for m in methods] for mode in LABELS}
    for label, values in fields.items():
        row[label + "_gt1_methods"] = None if None in values else sum(v > 1 for v in values)
        for base in ("old", "weighted"):
            if base == label:
                continue
            earlier = fields[base]
            valid = None not in values and None not in earlier
            row[label + "_rank_changes_vs_" + base] = sum(
                m[label + "_rma_rank"] != m[base + "_rma_rank"] for m in methods) if valid else None
            row[label + "_reversals_vs_" + base] = sum(
                (values[a] - values[b]) * (earlier[a] - earlier[b]) < 0
                for a, b in combinations(range(len(values)), 2)) if valid else None


def replay_rows(metrics):
    rows = []
    for m in REPLAY:
        for scope in SCOPES:
            for label in LABELS:
                row = dict(method=m, scope=scope, reference=label)
                for quantity in ("gap_pp", "rma"):
                    field = label + "_" + quantity
                    domain, organ = ([metrics[s, m, seed, scope][field] for seed in SEEDS]
                                     for s in ("domain", "organ"))
                    summarize(row, "domain_" + quantity, domain)
                    summarize(row, "organ_" + quantity, organ)
                    diffs = [None if a is None or b is None else a - b for a, b in zip(domain, organ)]
                    field = "domain_minus_organ_" + quantity
                    summarize(row, field, diffs)
                    delta = row[field + "_mean"]
                    row[field + "_positive_seeds"] = None if delta is None else sum(v > 0 for v in diffs)
                    row[field + "_direction"] = ("undefined" if delta is None else
                                                  "domain" if delta > 0 else "organ" if delta < 0 else "tie")
                rows.append(row)
    return rows


def compute(acquisition_rows, weighted_rows, endpoint_rows):
    acq, refs, selection, details, zeros = references(acquisition_rows, weighted_rows, endpoint_rows)
    metrics = {(s, m, i, scope): seed_metrics(s, m, i, scope, acq, refs)
               for s in TASKS for m in METHODS[s] for i in SEEDS for scope in SCOPES}
    sites, scenarios, methods = [], [], []
    for s, tasks in TASKS.items():
        for t, site in tasks.items():
            sites.append(dict(scenario=s, task=t, site=site) | reference_summary(s, [t], refs))
        group = method_rows(s, metrics)
        methods.extend(group)
        overview = reference_summary(s, tasks, refs)
        rank_summary(overview, group)
        scenarios.append(overview)
    return {
        "selection.csv": selection,
        "reference_by_seed.csv": details,
        "site_summary.csv": sites,
        "scenario_summary.csv": scenarios,
        "method_summary.csv": methods,
        "seed_metrics.csv": list(metrics.values()),
        "gap_sensitivity.csv": replay_rows(metrics),
        "zero_references.csv": zeros,
    }


def main():
    outputs = ROOT / "results"
    tables = compute(read_rows(ROOT / "inputs" / "acquisition.csv"),
                     read_rows(ROOT / "inputs" / "weighted_last.csv"),
                     read_rows(outputs / "endpoints.csv"))
    for name, records in tables.items():
        fields = list(records[0]) if records else ZERO_FIELDS
        with (outputs / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    for row in tables["selection.csv"]:
        print(row["scenario"], row["task"], row["site"], "selected", row["selected_recipe"])
    for row in tables["scenario_summary.csv"]:
        print(row["scenario"], "mean RMA above one (of 17)")
        for label in LABELS:
            n = row[label + "_gt1_methods"]
            print(label, n if n is not None else "undefined")
    if tables["zero_references.csv"]:
        print("Zero references detected. See results/zero_references.csv for affected entries.")


if __name__ == "__main__":
    main()
