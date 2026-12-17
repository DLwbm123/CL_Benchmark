"""Build the four Class-CL HDF5 files from authorized CT pairs and a split file."""
import json
import os
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
from skimage.transform import rescale

TASKS = ("myo_lv_la", "ra_rv", "ao_pa")
CODES = (205, 420, 500, 550, 600, 820, 850)
GROUPS = ((205, 420, 500), (550, 600), (820, 850))
WHOLE = "whole_heart_test"


def read_split(path):
    """Read a minimal ordered split or the controlled output of make_mapping.py."""
    split = json.loads(Path(path).read_text(encoding="utf-8"))
    if "benchmark" in split:
        tasks = split["benchmark"]
        test = [row["ct_id"] for row in tasks[WHOLE]["test"]]
        for task in TASKS:
            if [row["ct_id"] for row in tasks[task]["test"]] != test:
                raise ValueError("The test case order must agree across all four files")
        split = {
            part: [[row["ct_id"] for row in tasks[t][part]] for t in TASKS]
            for part in ("train", "val")
        }
        split["test"] = test
    for part, size in (("train", 15), ("val", 2)):
        groups = split[part]
        if len(groups) != 3 or any(not isinstance(g, list) or len(g) != size for g in groups):
            raise ValueError(f"Expected three {part} groups of {size} cases")
    if not isinstance(split["test"], list) or len(split["test"]) != 9:
        raise ValueError("Expected nine shared test cases")
    cases = [case for group in [*split["train"], *split["val"], split["test"]] for case in group]
    if not all(isinstance(case, str) and case.isdecimal() for case in cases):
        raise ValueError("Use digit strings for CT case keys")
    if len(set(cases)) != 60:
        raise ValueError("Case overlap within or between splits")
    return split


def crop(array, depth):
    target = (256, 256, depth)
    padding = []
    for size, wanted in zip(array.shape, target):
        extra = max(wanted - size, 0)
        padding.append((extra // 2, extra - extra // 2))
    padded = np.pad(array, padding, mode="constant")
    start = [size // 2 - wanted // 2 for size, wanted in zip(padded.shape, target)]
    return padded[tuple(slice(i, i + n) for i, n in zip(start, target))]


def read_pair(folder, case):
    image = nib.load(folder / f"ct_{case}_image.nii.gz")
    labels = nib.load(folder / f"ct_{case}_label.nii.gz")

    def scale(volume):
        if volume.ndim != 3:
            raise ValueError("Expected 3-D volumes")
        x, y, z = volume.header.get_zooms()
        if not np.isclose(x, y) or min(x, y, z) <= 0:
            raise ValueError("Expected positive spacing and square in-plane pixels")
        return float(x), float(x), float(z)

    # The scan and annotation can be sampled on different native grids.
    pixels = rescale(image.get_fdata().astype(np.float32), scale(image))
    mask = rescale(labels.get_fdata(), scale(labels), order=0, anti_aliasing=False)
    return pixels, mask


def encode(pair, depth, classes):
    pixels, mask = (crop(array, depth) for array in pair)
    sd = pixels.std()
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("Invalid intensity range")
    pixels = (pixels - pixels.mean()) / sd
    local = np.zeros(mask.shape, dtype=np.uint8)
    for label, code in enumerate(classes, 1):
        local[mask == code] = label
    return pixels, local


def write_part(handle, part, cases, folder, classes, depth):
    shape = (256, 256, depth * len(cases))
    chunk = (64, 64, 25)
    images = handle.create_dataset(f"{part}_images", shape, chunks=chunk, dtype="f4")
    labels = handle.create_dataset(f"{part}_labels", shape, chunks=chunk, dtype="u1")
    for i, case in enumerate(cases):
        x, y = encode(read_pair(folder, case), depth, classes)
        span = slice(i * depth, (i + 1) * depth)
        images[:, :, span] = x
        labels[:, :, span] = y
    handle[f"patient_info_{part}"] = np.arange(1, len(cases) + 1, dtype=np.int64) * depth - 1


def build(folder, split, dest):
    dest.mkdir(parents=True, exist_ok=False)
    for stage, task in enumerate(TASKS):
        with h5py.File(dest / f"{task}.h5", "x") as out:
            for part in ("train", "val", "test"):
                cases = split[part] if part == "test" else split[part][stage]
                write_part(out, part, cases, folder, GROUPS[stage], 100)
        print(f"Stage {stage + 1} complete", flush=True)
    with h5py.File(dest / f"{WHOLE}.h5", "x") as out:
        write_part(out, "test", split["test"], folder, CODES, 150)
    print("Prepared 45 training, 6 validation and 9 shared test cases.")


if __name__ == "__main__":
    os.umask(0o077)
    build(Path(os.environ["RAW_DIR"]), read_split(os.environ["SPLIT_FILE"]),
          Path(os.environ["OUTPUT_DIR"]))
