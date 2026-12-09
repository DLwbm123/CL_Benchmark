"""Check all four transitions without reading held-out test labels."""
import json
import math
from pathlib import Path
import torch

root = Path.cwd()
records = {}
for method in ("D2",):
    folder = root / "probe" / method
    summary = json.loads((folder / "summary.json").read_text())
    trainable = summary["trainable"]
    assert trainable and all(name.startswith("head.heads.0.") for name in trainable)
    training = summary["stages"]
    matrix = json.loads((folder / "val.private.json").read_text())
    assert [row["name"] for row in training] == ["UtahI", "UCL", "Lits", "brain"]
    assert all(row["steps"] == 12 and math.isfinite(row["val"]) for row in training)
    assert [len(row) for row in matrix.values()] == [1, 2, 3, 4]
    assert all(math.isfinite(item["score"]) for row in matrix.values() for item in row)
    previous = None
    for stage in range(1, 5):
        path = folder / f"s{stage:02}.pt"
        weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["delta"]
        assert weights and all(name.startswith("head.heads.") for name in weights)
        if previous is not None:
            for task in range(stage - 1):
                prefix = f"head.heads.{task}."
                keys = [name for name in weights if name.startswith(prefix)]
                assert keys and all(torch.equal(weights[name], previous[name]) for name in keys)
        previous = weights
    records[method] = {"stages": 4, "steps_per_stage": 12,
                       "peak_mib": max(row["gpu_peak_mib"] for row in training),
                       "prior_decoders_preserved": True,
                       "trainable_parameters": sum(trainable.values())}
(root / "qualification.json").write_text(json.dumps(records, indent=2))
temporary = root / "ready.next"
temporary.write_text((root / "formal.json").read_text())
temporary.replace(root / "ready.json")
print("Organ preflights passed: four tasks, preserved decoders, validation matrices.", flush=True)
