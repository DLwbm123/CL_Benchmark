"""Summarize completed cohort runs without exporting patient-level data."""
from itertools import product
from pathlib import Path
from statistics import mean, stdev
import json
import sys

KEYS = ("wcd", "old_dice", "new_dice", "old_bwt")
METHODS = ("sgd", "mib")
ARMS = ("disjoint", "reuse")
SEEDS = range(1, 6)


def describe(values):
    assert len(values) == 5
    return {"n": len(values), "mean": mean(values), "sd": stdev(values)}


def aggregate(data, shared_anchor):
    rows = data["case_dice"]
    assert len(rows) == 3 and all(len(cases) == 9 for cases in rows)
    rows = [shared_anchor, *rows[1:]]
    stage = [[mean(x for x in col if x is not None) for col in zip(*cases)] for cases in rows]
    assert list(map(len, stage)) == [3, 5, 7]
    last = stage[2]
    originally_learned = stage[0] + stage[1][3:5]
    return {"wcd": mean(last), "old_dice": mean(last[:5]), "new_dice": mean(last[5:]),
            "old_bwt": mean(last[i] - originally_learned[i] for i in range(5)),
            "class_dice_by_stage": stage}


def collect(folder):
    state = json.loads((folder / "state.json").read_text())
    assert state["status"] == "DONE"
    jobs = json.loads((folder / "jobs.json").read_text())["formal"]
    records = {}
    for job in jobs:
        entry = state["jobs"][job["name"]]
        assert entry["state"] == "DONE" and entry["exit"] == 0 and entry["gpu"] in (6, 7)
        result = json.loads((folder / job["name"] / "scores.private.json").read_text())
        assert result["job"] == job
        assert [x["updates"] for x in result["stages"]] == [28200, 28200]
        assert [x["epochs"] for x in result["stages"]] == [150, 150]
        records[job["method"], job["arm"], job["seed"]] = result
    assert len(jobs) == len(records) == 20 and set(records) == set(product(METHODS, ARMS, SEEDS))
    values = {}
    max_anchor_gap = 0.0
    for method, seed in product(METHODS, SEEDS):
        disjoint, reuse = (records[method, arm, seed] for arm in ARMS)
        left, right = (record["case_dice"][0] for record in (disjoint, reuse))
        assert len(left) == len(right) == 9
        shared_anchor = []
        # Independently scored copies of the same anchor can differ slightly under GPU inference.
        # Use their mean as a single symmetric BWT reference within each pair.
        for case_left, case_right in zip(left, right):
            assert len(case_left) == len(case_right) == 3
            shared_case = []
            for a, b in zip(case_left, case_right):
                assert (a is None) == (b is None)
                if a is None:
                    shared_case.append(None)
                else:
                    max_anchor_gap = max(max_anchor_gap, abs(a - b))
                    shared_case.append((a + b) / 2)
            shared_anchor.append(shared_case)
        for arm, record in zip(ARMS, (disjoint, reuse)):
            values[method, arm, seed] = aggregate(record, shared_anchor)
    assert max_anchor_gap < 0.0005, f"Unexpectedly large shared-anchor difference: {max_anchor_gap}"
    by_arm, paired, interactions = {}, {}, {}
    for method in METHODS:
        paired[method] = {key: describe([values[method, "reuse", i][key] -
                                         values[method, "disjoint", i][key] for i in SEEDS])
                          for key in KEYS}
        for arm in ARMS:
            by_arm[f"{method}/{arm}"] = {key: describe(
                [values[method, arm, i][key] for i in SEEDS]) for key in KEYS}
    for key in KEYS:
        gains = {arm: [values["mib", arm, i][key] - values["sgd", arm, i][key] for i in SEEDS]
                 for arm in ARMS}
        interactions[key] = {
            "mib_minus_sgd": {arm: describe(gains[arm]) for arm in ARMS},
            "gain_reuse_minus_disjoint": describe([a - b for a, b in zip(gains["reuse"], gains["disjoint"])]),
        }
    seconds = state["end_epoch"] - state["start_epoch"]
    assert 0 < seconds < 24 * 3600
    return {"finished": len(values), "seeds": list(SEEDS), "seconds": seconds,
            "max_pre_normalization_case_class_anchor_gap": max_anchor_gap,
            "added_bytes": state["bytes"] - state["bytes_at_start"], "results": by_arm, "paired": paired,
            "interactions": interactions,
            "per_seed": {f"{method}/{arm}/{seed}": v for (method, arm, seed), v in values.items()}}


if __name__ == "__main__":
    print(json.dumps(collect(Path(sys.argv[1])), indent=2))
