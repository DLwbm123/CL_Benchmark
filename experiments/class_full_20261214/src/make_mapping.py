"""Map existing benchmark volume blocks to original CT cases using sampled labels."""
import json
from pathlib import Path
import os

import h5py
import numpy as np

LABELS = (205, 420, 500, 550, 600, 820, 850)
TASKS = {"myo_lv_la": (1, 2, 3), "ra_rv": (4, 5), "ao_pa": (6, 7),
         "whole_heart_test": tuple(range(1, 8))}


def coordinates(z):
    return [np.arange(24, 240, 9), np.arange(24, 240, 9), np.arange(2, z, 4)]


def raw_sample(volume, spacing, coords, z, xy=256):
    shape = np.asarray(volume.shape)
    scaled = np.rint(shape * [spacing[0], spacing[0], spacing[-1]]).astype(int)
    target = (xy, xy, z)
    raster = []
    for axis, points in enumerate(coords):
        padded = max(scaled[axis], target[axis])
        crop_start = padded // 2 - target[axis] // 2
        pad_start = (padded - scaled[axis]) // 2
        raster.append(points + crop_start - pad_start)
    index = [np.floor((pts + 0.5) * size / res).astype(int)
             for pts, size, res in zip(raster, shape, scaled)]
    valid = np.ones(tuple(map(len, coords)), dtype=bool)
    for i in range(3):
        local = [1, 1, 1]
        local[i] = len(coords[i])
        valid &= ((raster[i] >= 0) & (raster[i] < scaled[i])).reshape(local)
    out = volume[np.ix_(*(np.clip(idx, 0, n - 1) for idx, n in zip(index, shape)))]
    return np.where(valid, out, 0)


def collect_raw(raw):
    import nibabel as nib

    files = sorted(raw.glob("ct_*_label.nii.gz"))
    assert files
    cases, samples, raw_labels = [], {100: [], 150: []}, {}
    for path in files:
        key = path.name.split("_")[1]
        img = nib.load(path)
        volume = np.asarray(img.dataobj)
        # Keep the anatomical IDs and original array geometry.
        present = np.unique(volume)
        raw_labels[key] = [int(v) for v in present]
        cases.append(key)
        for z, pool in samples.items():
            native = raw_sample(volume, img.header.get_zooms(), coordinates(z), z)
            pool.append(np.array([native == label for label in LABELS]))
    return cases, {z: np.stack(pool) for z, pool in samples.items()}, raw_labels


def collect_h5(folder):
    out = {}
    for stem, ids in TASKS.items():
        with h5py.File(folder / f"{stem}.h5") as source:
            splits = {}
            for split in ("train", "val", "test"):
                if f"{split}_labels" not in source:
                    continue
                ends = np.array(source[f"patient_info_{split}"], dtype=int) + 1
                dset = source[f"{split}_labels"]
                starts = np.r_[0, ends[:-1]]
                assert ends[-1] == dset.shape[2] and len(set(ends - starts)) == 1
                z = int(ends[0])
                coords = coordinates(z)
                # Read rows laid out contiguously by case then reshape into blocks.
                data = np.stack([np.asarray(dset[x, :, :])[coords[1]] for x in coords[0]])
                blocks = []
                for a, b in zip(starts, ends):
                    y = data[:, :, a:b][:, :, coords[2]]
                    blocks.append(y.tolist())
                splits[split] = blocks
        out[stem] = splits
    return out


def match(cases, samples, raw_labels, benchmark):
    output = {"raw_label_codes": raw_labels, "benchmark": {}}
    for task, splits in benchmark.items():
        ids = TASKS[task]
        out_splits = {}
        for split, blocks in splits.items():
            z = 150 if task == "whole_heart_test" else 100
            atlas = samples[z][:, np.array(ids) - 1]
            atlas = atlas.reshape(len(cases), len(ids), -1)
            aa = atlas.sum(axis=2)
            rows = []
            for number, block in enumerate(blocks):
                y = np.asarray(block)
                assert not (set(np.unique(y)) - set(range(len(ids) + 1))), (task, split)
                channels = np.array([y == label for label in range(1, len(ids) + 1)]).reshape(len(ids), -1)
                intersection = (atlas & channels[None, :, :]).sum(axis=(1, 2))
                den = aa.sum(1) + channels.sum()
                similarity = 2 * intersection / np.maximum(1, den)
                ranked = np.argsort(-similarity)
                rows.append({"block": number, "ct_id": cases[ranked[0]],
                             "dice": float(similarity[ranked[0]]), "second_dice": float(similarity[ranked[1]]),
                             "runner_up": cases[ranked[1]], "foreground_voxels": int(channels.sum())})
            out_splits[split] = rows
        output["benchmark"][task] = out_splits
    return output



if __name__ == "__main__":
    from recover import cohorts
    os.umask(0o077)
    dest = Path(os.environ["COHORT_FILE"])
    assert not dest.exists()
    h5 = collect_h5(Path(os.environ["ROOT_PATH"])/"data"/"MMWHS")
    registered = match(*collect_raw(Path(os.environ["RAW_DIR"])), h5)
    _, summary = cohorts(registered)
    with dest.open("x") as out:
        json.dump(registered, out, allow_nan=False)
    print(json.dumps(summary, allow_nan=False))
