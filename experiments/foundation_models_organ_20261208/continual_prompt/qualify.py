"""Qualify the three box-prompt paths from short validation-only runs."""

import json
import math
from pathlib import Path

import torch

root = Path.cwd()
records = {}
for arm, tasks in (
    ("P1", ("UtahI", "UCL", "Lits", "brain")),
    ("P2", ("UtahI", "UCL", "Lits", "brain")),
    ("P3", ("ISBI", "ISBI_1.5", "I2CVB", "UCL", "BIDMC", "HK")),
):
    folder = root / "probe" / arm
    training = json.loads((folder / "summary.json").read_text())["stages"]
    matrix = json.loads((folder / "val.private.json").read_text())
    assert tuple(row["name"] for row in training) == tasks
    assert all(row["steps"] == 12 and math.isfinite(row["val"]) for row in training)
    assert all(row["prompted_draws"] > 0 and math.isfinite(row["prompt_logit_delta"])
               and row["prompt_logit_delta"] > 0 for row in training)
    n = len(tasks)
    lengths = [len(row) for row in matrix.values()]
    assert lengths == ([n] * (n + 1) if arm == "P3" else list(range(1, n + 1)))
    assert all(math.isfinite(item["score"]) for row in matrix.values() for item in row)
    if arm != "P3":
        previous = None
        for stage in range(1, n + 1):
            path = folder / f"s{stage:02}.pt"
            weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["delta"]
            if previous is not None:
                for task in range(stage - 1):
                    keys = [name for name in weights if name.startswith(f"head.heads.{task}.")]
                    assert keys and all(torch.equal(weights[name], previous[name]) for name in keys)
            previous = weights
    records[arm] = {"stages": n, "steps_per_stage": 12,
                    "peak_mib": max(row["gpu_peak_mib"] for row in training),
                    "prompted_draws": [row["prompted_draws"] for row in training],
                    "minimum_prompt_logit_delta": min(row["prompt_logit_delta"] for row in training)}

(root / "qualification.json").write_text(json.dumps(records, indent=2))
temporary = root / "ready.next"
temporary.write_text((root / "formal.json").read_text())
temporary.replace(root / "ready.json")
print("Prompt paths validated across all stages.", flush=True)
