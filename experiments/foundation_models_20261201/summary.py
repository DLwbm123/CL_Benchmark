"""Derive the planned aggregate metrics from frozen evaluation records."""
import json
import os
from pathlib import Path
from statistics import mean, stdev

plan = json.loads(Path(os.getenv("METRIC_PLAN", "main.json")).read_text())
runs = {cfg["key"]: cfg for lane in plan["lanes"].values() for cfg in lane if not cfg.get("test")}


def strict_mean(values):
    values = list(values)
    return mean(values) if values and all(v is not None for v in values) else None


def delta(after, before):
    return after - before if after is not None and before is not None else None


def domain_scores(records, training):
    matrix = [[row["score"] for row in records[str(stage)]] for stage in range(1, 7)]
    initial = [row["score"] for row in records["initial"]]
    diagonal = [matrix[index][index] for index in range(6)]
    old_deltas = [delta(matrix[-1][i], diagonal[i]) for i in range(5)]
    relative = [d / start if d is not None and start else None
                for d, start in zip(old_deltas, diagonal)]
    accuracy, change = [], []
    for stage in range(5):
        for future in range(stage + 1, 6):
            accuracy.append(matrix[stage][future])
            change.append(delta(matrix[stage][future], initial[future]))
    last = training["stages"][-1]
    replay_counts = last["replay_unique_by_origin"]
    drr = 0.0
    if last["replay_draws"]:
        # D4's first-stage record belongs to its passive-anchor run.
        assert len(replay_counts) == 6 and len(training["stages"]) == 6
        drr = mean(n / stage["train_slices"]
                   for n, stage in zip(replay_counts[:5], training["stages"][:5]))
    return {"final_adice": strict_mean(matrix[-1]), "bwt": strict_mean(old_deltas),
            "bwtr": strict_mean(relative), "new_domain_dice": strict_mean(diagonal),
            "future_dice": strict_mean(accuracy), "efwt": strict_mean(change), "drr": drr,
            "inference_ms_per_slice": strict_mean(row["inference_ms_per_slice"] for row in records["6"])}


def class_scores(records):
    rows = [records[str(stage)]["classes"] for stage in (1, 2, 3)]
    final = rows[-1]
    learned = rows[0][:3] + rows[1][3:5] + final[5:7]
    old_bwt = strict_mean(delta(final[i], learned[i]) for i in range(5))
    confusion = records["3"]["confusion"]
    old_pixels = sum(sum(row) for row in confusion[1:6])
    return {"foreground_wcd": strict_mean(final), "old_class_bwt": old_bwt,
            "old_class_dice": strict_mean(final[:5]), "new_class_dice": strict_mean(final[5:7]),
            "old_to_background": sum(row[0] for row in confusion[1:6]) / old_pixels if old_pixels else None,
            "old_to_new": sum(row[6] + row[7] for row in confusion[1:6]) / old_pixels if old_pixels else None,
            "inference_ms_per_slice": records["3"]["inference_ms_per_slice"]}


def load(run):
    directory = Path(run["output"])
    records = json.loads((directory / "test.private.json").read_text())
    training = json.loads((directory / "summary.json").read_text())
    if run.get("anchor"):
        anchor = json.loads((Path(run["anchor"]) / "summary.json").read_text())
        training["stages"].insert(0, anchor["stages"][0])
    values = domain_scores(records, training) if run["method"].startswith("D") else class_scores(records)
    with (directory / "run.log").open() as file:
        ready = json.loads(next(line for line in file if line.startswith('{"event": "ready"')))
    values.update(total_params=ready["total_params"], trainable_params=ready["trainable_params"],
                  peak_mib=max(stage["gpu_peak_mib"] for stage in training["stages"]),
                  logical_train_seconds=sum(stage["elapsed_seconds"] for stage in training["stages"]),
                  checkpoint_bytes=sum(path.stat().st_size for path in directory.glob("s*.pt")))
    return values


by_method = {}
for config in runs.values():
    by_method.setdefault(config["method"], {})[config["seed"]] = load(config)


def describe(rows):
    return {metric: {"n": len(observed),
                     "mean": mean(observed) if observed else None,
                     "sample_sd": stdev(observed) if len(observed) > 1 else None}
            for metric in next(iter(rows.values()))
            for observed in [[row[metric] for row in rows.values() if row[metric] is not None]]}


paired = {}
for method, reference, metric in [("D2", "D1", "final_adice"), ("D2", "D1", "bwt"),
                                  ("D3", "D2", "final_adice"), ("D3", "D2", "bwt"),
                                  ("D4", "D3", "final_adice"), ("D4", "D3", "bwt"),
                                  ("C2", "C1", "foreground_wcd"), ("C2", "C1", "old_class_bwt"),
                                  ("C3", "C2", "foreground_wcd"), ("C3", "C2", "old_class_bwt")]:
    observed = {seed: {metric: delta(row[metric], by_method[reference][seed][metric])}
                for seed, row in by_method[method].items()}
    paired[f"{method}-{reference}/{metric}"] = {"paired": observed, "statistics": describe(observed)}
Path(os.getenv("METRIC_OUTPUT", "aggregate.json")).write_text(json.dumps(
    {"by_seed": by_method, "summary": {k: describe(v) for k, v in by_method.items()}, "contrasts": paired},
    indent=2, allow_nan=False))
