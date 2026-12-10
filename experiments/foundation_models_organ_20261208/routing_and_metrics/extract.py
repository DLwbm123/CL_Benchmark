"""Recover only task-level aggregates and protocol labels from archived evaluations."""
from ast import literal_eval
from pathlib import Path
from statistics import mean
import csv
import json
import os
import re

ROOT = Path(os.environ.get("BUNDLE_ARCHIVE", "/data/bmw"))
RUNS = ROOT / "CL_Benchmark" / "experiments"
OLD = ROOT / "results"
SETTINGS = {"seq-prostate": (6, ("sgd", "er", "ewc_on", "lwf")),
            "seq-mmwhs": (3, ("sgd", "er", "mib")),
            "seq-taskincre": (4, ("sgd", "er"))}
ADAPTED = {"seq-prostate": ("s3r", "ted"), "seq-mmwhs": ("cit", "clip_cis", "nest"),
           "seq-taskincre": ("cit_organ", "clip_cis_organ", "ewf_organ")}
SOURCES = {"D1": "SAM Full FT", "D2": "SAM Decoder-only", "D3": "SAM LoRA",
           "D4": "SAM LoRA + ER", "D5": "SAM LoRA + EWC"}


def read_log(path, n):
    text = path.read_text(errors="replace")
    matrix = re.findall(r"^.*?\bResults: (\[\[.*\]\])\s*$", text, re.M)
    initial = re.findall(r"^(\[[0-9.eE, \-]+\])\s*$", text, re.M)
    efwt = re.findall(r"Forward Transfer for Dice: ([0-9.eE\-]+)", text)
    scores = literal_eval(matrix[-1]) if matrix else []
    if len(scores) != n or any(len(row) != n for row in scores):
        return None
    initial = [literal_eval(row) for row in initial]
    initial = next((row for row in initial if len(row) == n), None)
    recorded = float(efwt[-1]) if efwt else None
    if n == 6 and recorded is not None and initial is not None:
        recalculated = mean(scores[i][j] - initial[j] for j in range(1, n) for i in range(j))
        assert abs(recalculated - recorded) < 1e-6, (path.name, recorded, recalculated)
    return {"source": str(path.relative_to(ROOT)), "matrix": scores,
            "initial": initial, "efwt_logged": recorded}


def read_legacy(setting, method, seed, n):
    group = OLD / setting / method
    for path in sorted(group.glob(f"test_{seed:03d}_*.log"), reverse=True):
        header = path.read_text(errors="replace").splitlines()[:3]
        reference = f"{setting}/{method}/{seed:03d}"
        if not any(reference in line and "n_epochs=150" in line for line in header):
            continue
        record = read_log(path, n)
        if record:
            return record
    raise ValueError(f"No matching complete source for {setting}/{method}/{seed}")


def retrieve():
    rma_ref, rma_rows, fwt_rows, orders = {}, [], [], []
    for setting, (n, legacy) in SETTINGS.items():
        rma_ref[setting] = {
            str(seed): read_legacy(setting, "rma", seed, n) for seed in range(1, 6)}
        for seed in range(1, 6):
            for method in (*legacy, *ADAPTED[setting]):
                if method in legacy:
                    record = read_legacy(setting, method, seed, n)
                    track = "ResUNet legacy"
                else:
                    folder = RUNS / "20261026" / "runs" / f"{method}_s{seed}"
                    record = read_log(folder / "test.log", n)
                    assert record
                    track = "ResUNet adaptation vs legacy standalone reference"
                row = dict(record, seed=seed, method=method, setting=setting, track=track)
                rma_rows.append(row)
                if setting == "seq-prostate":
                    fwt_rows.append(dict(row, order=["1", "2", "3", "4", "5", "6"]))

    with (OLD / "test_results_order.csv").open() as source:
        order_index = list(csv.DictReader(source))
    for row in order_index:
        method = Path(row["pretrain"]).parent.name
        order = literal_eval(row["order"])
        assert sorted(order) == list("123456") and row["name"] == "order-A"
        matches = []
        for path in (OLD / "seq-prostate" / method).glob("test_order-A_*.log"):
            record = read_log(path, 6)
            if (record and record["efwt_logged"] is not None
                    and abs(record["efwt_logged"] - float(row["forward_transfer"])) < 1e-6
                    and abs(mean(record["matrix"][-1]) - float(row["mean_dice"])) < 1e-6):
                matches.append(record)
        assert len(matches) == 1, (method, len(matches))
        seed = int(row["seed"])
        orders.append(dict(matches[0], order=order, seed=seed, method=method, series="Order A"))
        default = read_legacy("seq-prostate", method, seed, 6)
        orders.append(dict(default, order=list("123456"), seed=seed, method=method, series="Default"))

    for key, method in SOURCES.items():
        for seed in range(1, 6):
            folder = "extensions" if key == "D5" else "main" if seed <= 3 else "added"
            path = RUNS / "20261201" / folder / f"s{seed}_{key}" / "test.private.json"
            records = json.loads(path.read_text())
            fwt_rows.append({"source": "20261201/aggregate5.json and archived stage scores",
                             "method": method, "seed": seed, "track": "SAM no box",
                             "order": list("123456"),
                             "matrix": [[r["score"] for r in records[str(i)]] for i in range(1, 7)],
                             "initial": [r["score"] for r in records["initial"]]})

    root = RUNS / "20261209_organ_prompt"
    group = json.loads((root / "aggregate.json").read_text())["P3"]
    formal = json.loads((root / "formal.json").read_text())
    for seed in range(1, 6):
        runs = [r for jobs in formal.values() for r in jobs
                if r["seed"] == seed and r["method"] == "D3" and not r.get("test")]
        assert len(runs) == 1
        records = json.loads((root / runs[0]["output"] / "test.private.json").read_text())
        fwt_rows.append({"source": "20261209_organ_prompt/aggregate.json and archived stage scores",
                         "method": "SAM LoRA", "seed": seed, "track": "SAM oracle boxes",
                         "order": list("123456"), "matrix": group["per_seed"][str(seed)]["dice_by_stage"],
                         "initial": [r["score"] for r in records["initial"]],
                         "efwt_logged": group["per_seed"][str(seed)]["prompted"]["efwt"]})
    return {"independent_references": rma_ref, "rma_runs": rma_rows, "transfer_runs": fwt_rows,
            "order_runs": orders}


if __name__ == "__main__":
    print(json.dumps(retrieve(), indent=2))
