"""Summarize inference-only boxes and the class-agnostic ROI extension."""

import math
from pathlib import Path
import json
import runpy
from statistics import mean

root = Path.cwd()
base = runpy.run_path(str(root / "report.py"))
state = base["state"]
load = base["load"]
seeds = base["seeds"]
summarize = base["summarize"]
difference = base["difference"]
scores = base["scores"]
references = base["reference"]


def summarize_rows(rows):
    summary = {}
    for section in ("baseline", "prompted", "difference"):
        keys = rows[1][section]
        summary[section] = {metric: summarize([row[section][metric] for row in rows.values()])
                            for metric in keys}
    return {**summary, "per_seed": rows}


def class_scores(path):
    data = load(path)
    early, middle, last = (data[str(stage)]["classes"] for stage in range(1, 4))
    assert (len(early), len(middle), len(last)) == (3, 5, 7)
    diagonal = early + middle[3:5] + last[5:7]
    assert all(math.isfinite(score) and 0 <= score <= 1 for score in diagonal + last)
    return {"foreground_wcd": mean(last), "old_class_bwt": mean(last[j] - diagonal[j] for j in range(5)),
            "old_class_dice": mean(last[:5]), "new_class_dice": mean(last[5:])}, last


inference = {}
for arm, tasks in (("P1", base["organ_tasks"]), ("P2", base["organ_tasks"]), ("P3", base["domain_tasks"])):
    rows = {}
    for seed in seeds:
        name = f"i{seed}_{arm}_eval"
        assert state["jobs"][name]["exit_code"] == 0
        prompted, matrix = scores(load(root / "inference" / f"s{seed}_{arm}" / "test.private.json"),
                                  arm == "P3", tasks)
        control = references[arm][str(seed)]["metrics"]
        rows[seed] = {"prompted": prompted, "baseline": control, "dice_by_stage": matrix,
                      "difference": {k: difference(v, control[k]) for k, v in prompted.items()}}
    inference[arm] = summarize_rows(rows)

domain = root / "reference" / "domain"
class_refs = {c["seed"]: c["output"]
              for lane in load(domain / "all_seeds.json")["lanes"].values()
              for c in lane if c["method"] == "C2" and not c.get("test")}
rows = {}
for seed in seeds:
    name = f"s{seed}_P4"
    assert state["jobs"][name]["exit_code"] == state["jobs"][name + "_eval"]["exit_code"] == 0
    trained = root / "formal" / name
    assert [x["steps"] for x in load(trained / "summary.json")["stages"]] == [9400] * 3
    prompted, per_class = class_scores(trained / "test.private.json")
    baseline, baseline_classes = class_scores(domain / class_refs[seed] / "test.private.json")
    rows[seed] = {"prompted": prompted, "baseline": baseline, "dice_by_class": per_class,
                  "baseline_dice_by_class": baseline_classes,
                  "difference": {k: difference(v, baseline[k]) for k, v in prompted.items()}}
output = {"inference_only": inference, "class_shared_roi": summarize_rows(rows)}
temporary = root / "supplement.next"
temporary.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
temporary.replace(root / "supplement.json")
