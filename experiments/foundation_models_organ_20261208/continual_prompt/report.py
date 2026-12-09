"""Compare prompted training with the archived same-seed no-prompt controls."""

import json
import math
from pathlib import Path
from statistics import mean, stdev

root = Path.cwd()
refs = root / "reference"
seeds = range(1, 6)
state = json.loads((root / "state.json").read_text())
assert state["status"] == "FINISHED"
organ_tasks = ("UtahI", "UCL", "Lits", "brain")
domain_tasks = ("ISBI", "ISBI_1.5", "I2CVB", "UCL", "BIDMC", "HK")


def load(path):
    return json.loads(path.read_text())


def scores(records, domain, tasks):
    n = len(tasks)
    matrix = [[item["score"] for item in records[str(stage)]] for stage in range(1, n + 1)]
    assert [len(row) for row in matrix] == ([n] * n if domain else list(range(1, n + 1)))
    assert all(math.isfinite(value) and 0 <= value <= 1 for row in matrix for value in row)
    diagonal = [matrix[i][i] for i in range(n)]
    changes = [matrix[-1][i] - diagonal[i] for i in range(n - 1)]
    result = {"final_adice": mean(matrix[-1]), "bwt": mean(changes),
              "bwtr": mean(change / start for change, start in zip(changes, diagonal))
              if min(diagonal[:-1]) > 0 else None,
              "new_task_dice": mean(diagonal)}
    if domain:
        initial = [item["score"] for item in records["initial"]]
        assert len(initial) == n and all(math.isfinite(value) for value in initial)
        result["efwt"] = mean(matrix[i][j] - initial[j] for i in range(n - 1) for j in range(i + 1, n))
    return result, matrix


def summarize(values):
    valid = [v for v in values if v is not None]
    return {"n": len(valid), "mean": mean(valid) if valid else None,
            "sample_sd": stdev(valid) if len(valid) > 1 else None}


def difference(a, b):
    return a - b if a is not None and b is not None else None


reference = {}
for arm, file, method in (("P1", "organ_sam.json", "O2"), ("P2", "organ_med.json", "M1")):
    source = load(refs / file)
    assert tuple(source["tasks"]) == organ_tasks
    reference[arm] = source["per_seed"][method]
domain_root = refs / "domain"
reference["P3"] = {}
for lane in load(domain_root / "all_seeds.json")["lanes"].values():
    for entry in lane:
        if entry.get("method") == "D3" and not entry.get("test"):
            metrics, matrix = scores(load(domain_root / entry["output"] / "test.private.json"), True, domain_tasks)
            reference["P3"][str(entry["seed"])] = {"metrics": metrics, "dice_by_stage": matrix}

groups = {}
for arm, tasks in (("P1", organ_tasks), ("P2", organ_tasks), ("P3", domain_tasks)):
    rows = {}
    for seed in seeds:
        name = f"s{seed}_{arm}"
        assert state["jobs"][name]["exit_code"] == state["jobs"][name + "_eval"]["exit_code"] == 0
        directory = root / "formal" / name
        stages = load(directory / "summary.json")["stages"]
        assert tuple(stage["name"] for stage in stages) == tasks
        assert all(stage["prompted_draws"] > 0 for stage in stages)
        prompted, matrix = scores(load(directory / "test.private.json"), arm == "P3", tasks)
        baseline = reference[arm][str(seed)]["metrics"]
        changes = {key: difference(value, baseline[key]) for key, value in prompted.items()}
        rows[seed] = {"prompted": prompted, "baseline": baseline, "difference": changes,
                      "dice_by_stage": matrix, "baseline_dice_by_stage": reference[arm][str(seed)]["dice_by_stage"],
                      "prompted_training_draws": [stage["prompted_draws"] for stage in stages]}
    keys = rows[1]["prompted"]
    groups[arm] = {"tasks": tasks, "per_seed": rows}
    for section in ("baseline", "prompted", "difference"):
        groups[arm][section] = {key: summarize([row[section][key] for row in rows.values()]) for key in keys}

temporary = root / "aggregate.next"
temporary.write_text(json.dumps(groups, indent=2, allow_nan=False) + "\n")
temporary.replace(root / "aggregate.json")
