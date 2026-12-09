"""Aggregate the five paired seeds after all Organ-CL jobs finish."""
import json
import math
from pathlib import Path
from statistics import mean, stdev

TASKS = ("UtahI", "UCL", "Lits", "brain")
SEEDS = range(1, 6)
root = Path.cwd()
state = json.loads((root / "state.json").read_text())
assert state["status"] == "FINISHED"


def describe(values):
    observed = [value for value in values if value is not None]
    return {
        "n": len(observed),
        "mean": mean(observed) if observed else None,
        "sample_sd": stdev(observed) if len(observed) > 1 else None,
    }


groups = {}
for method in ("M1", "M2", "M3"):
    rows = {}
    for seed in SEEDS:
        name = f"s{seed}_{method}"
        assert state["jobs"][name]["exit_code"] == state["jobs"][name + "_eval"]["exit_code"] == 0
        directory = root / "formal" / name
        raw = json.loads((directory / "test.private.json").read_text())
        train = json.loads((directory / "summary.json").read_text())
        checkpoints = train["stages"]
        assert tuple(stage["name"] for stage in checkpoints) == TASKS
        matrix = [[item["score"] for item in raw[str(stage)]] for stage in range(1, 5)]
        assert [len(row) for row in matrix] == [1, 2, 3, 4]
        assert all(math.isfinite(score) and 0 <= score <= 1 for row in matrix for score in row)
        final = matrix[-1]
        diagonal = [row[-1] for row in matrix]
        differences = [end - start for end, start in zip(final[:3], diagonal[:3])]
        relative = mean(change / start for change, start in zip(differences, diagonal[:3])) if min(diagonal[:3]) > 0 else None
        metrics = {"final_adice": mean(final), "bwt": mean(differences),
                   "bwtr": relative, "new_task_dice": mean(diagonal)}
        rows[seed] = {
            "metrics": metrics,
            "dice_by_stage": matrix,
            "trainable_parameters": sum(train["trainable"].values()),
            "peak_training_mib": max(stage["gpu_peak_mib"] for stage in checkpoints),
            "training_seconds": sum(stage["elapsed_seconds"] for stage in checkpoints),
            "final_test_inference_ms_per_slice": [item["inference_ms_per_slice"] for item in raw["4"]],
        }
    groups[method] = rows

keys = tuple(groups["M1"][1]["metrics"])
summary = {
    method: {key: describe([row["metrics"][key] for row in rows.values()]) for key in keys}
    for method, rows in groups.items()
}
paired = {}
for method in ("M2", "M3"):
    paired[method] = {}
    for key in keys:
        values = [(groups[method][seed]["metrics"][key], groups["M1"][seed]["metrics"][key]) for seed in SEEDS]
        paired[method][key] = describe([variant - baseline for variant, baseline in values
                                        if variant is not None and baseline is not None])
result = {"tasks": TASKS, "summary": summary, "paired_summary": paired, "per_seed": groups}
temporary = root / "aggregate.next"
temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
temporary.replace(root / "aggregate.json")
