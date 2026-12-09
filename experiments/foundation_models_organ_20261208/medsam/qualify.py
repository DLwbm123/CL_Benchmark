"""Check all four transitions without reading held-out test labels."""
import json
import math
from pathlib import Path
import torch

root = Path.cwd()
records = {}
for method in ("M1", "M2", "M3"):
    folder = root / "probe" / method
    training = json.loads((folder / "summary.json").read_text())["stages"]
    matrix = json.loads((folder / "val.private.json").read_text())
    assert [row["name"] for row in training] == ["UtahI", "UCL", "Lits", "brain"]
    assert all(row["steps"] == 12 and math.isfinite(row["val"]) for row in training)
    assert [len(row) for row in matrix.values()] == [1, 2, 3, 4]
    assert all(math.isfinite(item["score"]) for row in matrix.values() for item in row)
    later = training[1:]
    if method == "M2":
        assert all(row["replay_draws"] > 0 and sum(row["replay_unique_by_origin"]) > 0 for row in later)
    if method == "M3":
        assert all(row["ewc_penalty_total"] > 0 for row in later)
        assert all(row["fisher_mass"] > 0 for row in later[:-1])
    if method != "M1":
        assert (folder / "s01.pt").samefile(root / "probe" / "M1" / "s01.pt")
    previous = None
    for stage in range(1, 5):
        path = folder / f"s{stage:02}.pt"
        weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["delta"]
        if previous is not None:
            for task in range(stage - 1):
                prefix = f"head.heads.{task}."
                keys = [name for name in weights if name.startswith(prefix)]
                assert keys and all(torch.equal(weights[name], previous[name]) for name in keys)
        previous = weights
    records[method] = {"stages": 4, "steps_per_stage": 12,
                       "peak_mib": max(row["gpu_peak_mib"] for row in training),
                       "prior_decoders_preserved": True}
(root / "qualification.json").write_text(json.dumps(records, indent=2))
temporary = root / "ready.next"
temporary.write_text((root / "formal.json").read_text())
temporary.replace(root / "ready.json")
print("Organ preflights passed: four tasks, preserved decoders, validation matrices.", flush=True)
