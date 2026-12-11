"""Verify matched cohort identities and generate missing labels for the reuse arm."""
import json
from pathlib import Path
import sys

import h5py
import nibabel as nib
import numpy as np

from match import LABELS, TASKS, raw_sample


def get_ids(rows):
    assert all(r["dice"] >= 0.99999 and r["dice"] - r["second_dice"] > 0.03 for r in rows)
    ids = [r["ct_id"] for r in rows]
    assert len(set(ids)) == len(ids)
    return ids


def main(folder, raw, historical):
    records = json.loads((folder / "mapping.private.json").read_text())
    split = {task: {part: get_ids(rows) for part, rows in parts.items()}
             for task, parts in records["benchmark"].items()}
    stages = [split[task] for task in list(TASKS)[:3]]
    train = [set(stage["train"]) for stage in stages]
    val = [set(stage["val"]) for stage in stages]
    test = split["whole_heart_test"]["test"]
    assert all(stage["test"] == test for stage in stages)
    assert [len(group) for group in train] == [15, 15, 15]
    assert [len(group) for group in val] == [2, 2, 2] and len(test) == 9
    train_cohort, val_cohort, test_cohort = set.union(*train), set.union(*val), set(test)
    assert len(train_cohort) == 45 and len(val_cohort) == 6
    assert not (train_cohort & val_cohort or train_cohort & test_cohort or val_cohort & test_cohort)
    assert train_cohort | val_cohort | test_cohort == set(records["raw_label_codes"])
    keys = {"1000-series": sum(key.startswith("1") for key in test),
            "2000-series": sum(key.startswith("2") for key in test)}
    audit = {
        "raw_ct_pairs": len(records["raw_label_codes"]),
        "processed_block_count": sum(len(rows) for parts in records["benchmark"].values() for rows in parts.values()),
        "min_sparse_match_dice": min(row["dice"] for parts in records["benchmark"].values()
                                     for rows in parts.values() for row in rows),
        "min_margin_over_second_candidate": min(row["dice"] - row["second_dice"]
                                               for parts in records["benchmark"].values()
                                               for rows in parts.values() for row in rows),
        "training_by_stage": [len(group) for group in train],
        "validation_by_stage": [len(group) for group in val],
        "all_train": len(train_cohort), "all_val": len(val_cohort), "all_test": len(test),
        "stage_train_intersections": [[len(a & b) for b in train] for a in train],
        "split_intersections": [len(train_cohort & val_cohort), len(train_cohort & test_cohort),
                                len(val_cohort & test_cohort)],
        "test_challenge_numbering": keys,
        "identical_test_order_across_files": True,
    }
    target = folder / "labels.private.h5"
    candidate = target.with_suffix(".part")
    coords = (np.arange(256), np.arange(256), np.arange(100))
    with h5py.File(historical / "myo_lv_la.h5") as base, h5py.File(candidate, "w") as out:
        union = out.create_dataset("labels", (256, 256, 1500), dtype="u1",
                                   chunks=(64, 64, 100), compression="gzip", compression_opts=1)
        assert np.asarray(base["patient_info_train"]).tolist() == list(range(99, 1500, 100))
        for n, source in enumerate(stages[0]["train"]):
            mask = nib.load(raw / f"ct_{source}_label.nii.gz")
            native = raw_sample(np.asarray(mask.dataobj), mask.header.get_zooms(), coords, 100)
            labels = np.zeros(native.shape, dtype=np.uint8)
            for i, code in enumerate(LABELS, 1):
                labels[native == code] = i
            assert set(np.unique(labels)) == set(range(8))
            slices = slice(n * 100, (n + 1) * 100)
            first = np.where(labels <= 3, labels, 0)
            original = np.asarray(base["train_labels"][:, :, slices])
            assert np.array_equal(first, original), f"Reconstruction mismatch for block {n}"
            union[:, :, slices] = labels
            print(f"Validated full stage-one block {n + 1}/15", flush=True)
    candidate.replace(target)
    audit["exact_full_stage1_label_blocks_verified"] = 15
    (folder / "case_audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main(*(Path(x) for x in sys.argv[1:]))
