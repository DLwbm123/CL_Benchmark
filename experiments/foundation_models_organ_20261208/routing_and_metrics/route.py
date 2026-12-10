"""Case-level image routing and paired oracle scoring of frozen SAM checkpoints."""
import json
import os
from pathlib import Path
import time

from scipy.special import logsumexp
import numpy as np
import h5py
import torch

from worker import DATA, FILES, Data, Model, evaluate, restore

GROUP, NAMES = FILES["organ"]


def features(task, split):
    """Read only images, with case boundaries for validation or test pooling."""
    with h5py.File(DATA / GROUP / (NAMES[task] + ".h5"), "r") as source:
        images = source[f"{split}_images"]
        chunks = []
        for start in range(0, images.shape[-1], 64):
            x = images[:, :, start:start + 64].astype(np.float32)
            lo, hi = x.min(axis=(0, 1)), x.max(axis=(0, 1))
            unit = (x - lo) / np.maximum(hi - lo, 1e-6)
            pooled = unit.reshape(16, 16, 16, 16, -1).mean(axis=(1, 3)).reshape(256, -1)
            chunks.append(pooled.T)
        rows = np.concatenate(chunks)
        if split != "train":
            ends = np.asarray(source[f"patient_info_{split}"], dtype=int) + 1
            assert ends[-1] == len(rows) and np.all(np.diff(np.r_[0, ends]) > 0)
            rows = np.array([rows[a:b].mean(0) for a, b in zip(np.r_[0, ends[:-1]], ends)])
    assert np.isfinite(rows).all()
    return rows


def fit_router(train, val):
    # Equal domain weight, fixed ridge penalty, train-only feature normalization.
    x = np.concatenate(train).astype(np.float64)
    y = np.repeat(np.arange(len(train)), [len(rows) for rows in train])
    weight = np.concatenate([np.full(len(rows), 1 / len(rows)) for rows in train])
    center, scale = np.average(x, axis=0, weights=weight), x.std(0).clip(0.05)
    x = (x - center) / scale
    x = np.column_stack((x, np.ones(len(x))))
    penalty = np.eye(x.shape[1]) * 0.1
    penalty[-1, -1] = 0
    coeff = np.linalg.solve(x.T @ (x * weight[:, None]) + penalty,
                            x.T @ (np.eye(len(train))[y] * weight[:, None]))

    def logits(rows):
        z = np.column_stack(((rows - center) / scale, np.ones(len(rows))))
        return z @ coeff

    def assess(groups, temperature):
        matrix = np.zeros((len(groups), len(groups)), dtype=int)
        nll, routes = [], []
        for task, rows in enumerate(groups):
            scores = logits(rows) / temperature
            chosen = scores.argmax(1)
            np.add.at(matrix[task], chosen, 1)
            nll.append(np.mean(logsumexp(scores, axis=1) - scores[:, task]))
            routes.append(chosen)
        return float(np.mean(nll)), matrix.tolist(), routes

    temperature = min((0.05, 0.1, 0.2, 0.5, 1.0, 2.0),
                      key=lambda t: assess(val, t)[0])
    return temperature, assess(val, temperature)[:2], lambda rows: assess(rows, temperature)


def make_routes(split):
    train = [features(task, "train") for task in range(len(NAMES))]
    val = [features(task, "val") for task in range(len(NAMES))]
    routers = [fit_router(train[:n], val[:n]) for n in range(1, len(NAMES) + 1)]
    heldout = val if split == "val" else [features(task, split) for task in range(len(NAMES))]
    records, assignments = [], []
    for n, (temperature, (validation_nll, validation), predict) in enumerate(routers, 1):
        nll, confusion, routes = predict(heldout[:n])
        records.append({"temperature": temperature, "validation_nll": validation_nll,
                        "validation_confusion": validation, "nll": nll, "confusion": confusion})
        assignments.append(routes)
    return records, assignments


def score_model(method, seed, base, split, assignments, heldout, stages):
    torch.manual_seed(seed)
    model = Model(method, 8, 16, "organ").cuda().eval()
    source = base / f"s{seed}_{method}"
    prior = json.loads((source / "test.private.json").read_text()) if split == "test" else None
    rows = []
    for stage in range(stages):
        saved = torch.load(source / f"s{stage + 1:02}.pt", weights_only=True, map_location="cpu")
        assert saved["stage"] == stage + 1
        restore(model, saved["delta"])
        row = []
        for task, data in enumerate(heldout[:stage + 1]):
            model.head.select(task)
            record = evaluate(model, data, 2, [1], 8)
            oracle = [block[0] for block in record["blocks"]]
            if prior is not None:
                assert abs(record["score"] - prior[str(stage + 1)][task]["score"]) <= 2e-6
            routes = assignments[stage][task]
            assert len(oracle) == len(routes)
            eligible = [(value, int(route)) for value, route in zip(oracle, routes) if value is not None]
            assert eligible
            # A foreign head emits a different semantic label, so it earns zero target Dice.
            total = sum(value for value, route in eligible)
            kept = sum(value for value, route in eligible if route == task)
            row.append({"oracle": total / len(eligible), "image": kept / len(eligible),
                        "scored": len(eligible), "all_cases": len(oracle),
                        "misses": sum(route != task for _, route in eligible)})
        rows.append(row)
    return rows


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    out = Path(os.environ["BUNDLE_OUT"])
    method = os.environ["BUNDLE_ARM"]
    base = Path(os.environ["BUNDLE_BASE"])
    split = os.environ["BUNDLE_SPLIT"]
    assert split in ("val", "test") and method in ("D2", "O2")
    started = time.monotonic()
    router, assignments = make_routes(split)
    heldout = [Data("organ", task, split) for task in range(len(NAMES))]
    results = {}
    for seed in (1, 2, 3, 4, 5) if split == "test" else (1,):
        results[str(seed)] = score_model(method, seed, base, split, assignments, heldout, 4)
        print(json.dumps({"event": "seed_complete", "seed": seed,
                          "seconds": time.monotonic() - started}), flush=True)
    result = {"method": method, "split": split, "tasks": NAMES, "router": router,
              "seeds": results, "seconds": time.monotonic() - started}
    (out / f"{method}-{split}.json").write_text(json.dumps(result, indent=2) + "\n")
