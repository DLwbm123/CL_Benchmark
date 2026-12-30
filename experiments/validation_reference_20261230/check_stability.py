"""UCL learning-rate sensitivity, separate from the frozen A/B selection.

Run after compare.py, in the same directory. Uses the Python standard library
and shared definitions from compare.py. Dice values are percentages. The
val_gate is 1 only when C passes both criteria in BOTH scenarios. The RMA
comparison is always written, independently of that gate. The C variant
changes only the UCL denominator in each scenario. A zero denominator leaves
the affected RMA summary blank and identifies the task and seed.
"""
import csv
from pathlib import Path
from statistics import mean

from compare import (KEYS, METHODS, SEEDS, TASKS, UCL, choose, dice, indexed,
                     read_rows, summarize)

ROOT = Path(__file__).resolve().parent


def index_c(rows):
    expected = {(s, t, i) for s, t in UCL.items() for i in SEEDS}
    result = {}
    for r in rows:
        k = r["scenario"], int(r["task"]), int(r["seed"])
        if r["recipe"] != "C" or k not in expected or k in result:
            raise ValueError(f"Unexpected or duplicate C endpoint at {k}")
        result[k] = r
    if result.keys() != expected:
        raise ValueError(f"Missing C endpoints: {sorted(expected - result.keys())}")
    return result


def validation_gate(ab, c):
    """Read only validation scores and epochs before computing the global gate."""
    for k, r in (*ab.items(), *c.items()):
        if not 1 <= int(r["best_epoch"]) <= 150 or dice(r["best_val"]) < dice(r["last_val"]):
            raise ValueError(f"Invalid validation endpoint at {k}")
    selected, _ = choose({k: r["best_val"] for k, r in ab.items()})
    summary = []
    for s, t in UCL.items():
        row = dict(scenario=s, task=t, site=TASKS[s][t], selected_recipe=selected[s, t])
        for recipe, group in (("B", [ab[s, t, i, "B"] for i in SEEDS]),
                              ("C", [c[s, t, i] for i in SEEDS])):
            scores = [dice(r["best_val"]) for r in group]
            epochs = [int(r["best_epoch"]) for r in group]
            summarize(row, recipe + "_best_val", scores)
            row[recipe + "_min_val"] = min(scores)
            # In a tie, report the earliest seed. Epoch list is in seed order 1..5.
            j = scores.index(min(scores))
            row[recipe + "_min_seed"] = SEEDS[j]
            row[recipe + "_min_seed_epoch"] = epochs[j]
            row[recipe + "_best_epochs"] = "|".join(map(str, epochs))
        row["mean_gain_pp"] = row["C_best_val_mean"] - row["B_best_val_mean"]
        row["min_gain_pp"] = row["C_min_val"] - row["B_min_val"]
        row["scenario_pass"] = int(row["mean_gain_pp"] >= 0 and row["min_gain_pp"] > 0)
        summary.append(row)
    gate = int(all(r["scenario_pass"] for r in summary))
    for row in summary:
        row["val_gate"] = gate
    return selected, summary, gate


def rma_rows(acquisition, references, gate):
    rows = []
    for s, methods in METHODS.items():
        for method in methods:
            row = dict(scenario=s, method=method, val_gate=gate)
            scores = {}
            for label, denoms in references.items():
                zeros = [(t, i) for t in TASKS[s] for i in SEEDS if denoms[s, t, i] == 0]
                row[label + "_zero_keys"] = "|".join(f"task{t}_seed{i}" for t, i in zeros)
                scores[label] = [
                    None if any(denoms[s, t, i] == 0 for t in TASKS[s]) else
                    mean(acquisition[s, t, i, method] / denoms[s, t, i] for t in TASKS[s])
                    for i in SEEDS
                ]
                summarize(row, label + "_rma", scores[label])
            # Paired seed differences, C minus frozen A/B.
            summarize(row, "delta_rma", (None if x is None or y is None else y - x
                                         for x, y in zip(scores["selected_best"], scores["ucl_c"])))
            rows.append(row)
    return rows


def compute(endpoint_rows, stability_rows, reference_rows, acquisition_rows):
    ab, c = indexed(endpoint_rows, "recipe"), index_c(stability_rows)
    selected, summary, gate = validation_gate(ab, c)
    for row in summary:
        s, t = row["scenario"], row["task"]
        summarize(row, "B_best_test", (dice(ab[s, t, i, "B"]["best_test"]) for i in SEEDS))
        summarize(row, "C_best_test", (dice(c[s, t, i]["best_test"]) for i in SEEDS))
    frozen = indexed(reference_rows)
    acquisition = {k: dice(r["acquisition"]) for k, r in indexed(acquisition_rows, "method").items()}
    original, alternative = {}, {}
    for k in KEYS:
        s, t, _ = k
        chosen = selected[s, t]
        original[k] = dice(frozen[k]["selected_best"])
        if (frozen[k]["selected_recipe"] != chosen or
                original[k] != dice(ab[k + (chosen,)]["best_test"])):
            raise ValueError(f"Frozen reference differs from A/B selection at {k}")
        alternative[k] = dice(c[k]["best_test"]) if t == UCL[s] else original[k]
    methods = rma_rows(acquisition, {"selected_best": original, "ucl_c": alternative}, gate)
    for row in summary:
        s = row["scenario"]
        for label, den in (("ab", original), ("ucl_c", alternative)):
            summarize(row, label + "_reference",
                      (mean(den[s, t, i] for t in TASKS[s]) for i in SEEDS))
            q = "selected_best" if label == "ab" else "ucl_c"
            group = [m for m in methods if m["scenario"] == s]
            field = q + "_rma_mean"
            values = [m[field] for m in group]
            row[label + "_gt1"] = None if None in values else sum(v > 1 for v in values)
            for item in group:
                item[label + "_rank"] = (None if None in values else
                                          1 + sum(v > item[field] for v in values))
    return summary, methods


def main():
    d = ROOT / "results"
    summary, methods = compute(read_rows(d / "endpoints.csv"),
                               read_rows(d / "stability_endpoints.csv"),
                               read_rows(d / "reference_by_seed.csv"),
                               read_rows(ROOT / "inputs" / "acquisition.csv"))
    for name, rows in (("stability_summary.csv", summary), ("stability_rma.csv", methods)):
        with (d / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print("UCL validation gate", summary[0]["val_gate"])
    if any(r["selected_best_zero_keys"] or r["ucl_c_zero_keys"] for r in methods):
        print("Undefined ratios: see zero_keys in stability_rma.csv")


if __name__ == "__main__":
    main()
