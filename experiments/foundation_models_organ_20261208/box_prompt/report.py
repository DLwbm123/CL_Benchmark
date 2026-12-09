"""Compare the identical oracle-box cohort using published task-level counts only."""

import json
from pathlib import Path
import statistics

TASKS = ("UtahI", "UCL", "Lits", "brain")
root = Path.cwd()
models = {}
for code, model in (("A", "SAM"), ("B", "MedSAM")):
    raw = json.loads((root / f"{code}.json").read_text())
    tasks = raw["tasks"]
    assert list(tasks) == list(TASKS)
    if (root / "corrected").is_dir():
        corrected = json.loads((root / "corrected" / f"{code}.json").read_text())
        assert list(corrected["tasks"]) == ["UCL"]
        tasks["UCL"] = corrected["tasks"]["UCL"]
    for row in tasks.values():
        assert 0 <= row["dice"] <= 1
        assert 0 < row["cases"] <= row["all_cases"]
        assert 0 < row["slices"] <= row["all_slices"]
    models[model] = {"tasks": tasks, "macro_dice": statistics.mean(row["dice"] for row in tasks.values())}

counts = ("cases", "all_cases", "slices", "all_slices")
for task in TASKS:
    assert all(models["SAM"]["tasks"][task][metric] == models["MedSAM"]["tasks"][task][metric] for metric in counts)
result = {"protocol": "frozen weights, model-specific native box-prompted inference at 1024 pixels",
          "models": models}
output = root / "aggregate.json"
temporary = output.with_suffix(".next")
temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
temporary.replace(output)
