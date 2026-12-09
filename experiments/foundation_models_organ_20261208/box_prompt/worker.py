"""Evaluate native box-prompted SAM and MedSAM on matched positive test slices."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import statistics
import sys
import time

import h5py
import numpy as np
import torch
import torch.nn.functional as F
if deps := os.environ.get("BUNDLE_DEPS"):
    sys.path.append(deps)
from skimage.transform import resize

sys.path.insert(0, str(Path("vendor").resolve()))
from segment_anything import sam_model_registry
from segment_anything.utils.transforms import ResizeLongestSide

TASKS = ("UtahI", "UCL", "Lits", "brain")
INPUT_SIZE = 1024
BATCH = 4
ROOT = Path.cwd()
DATA = Path(os.environ["BUNDLE_DATA"]) / "Task_incre"
MODEL = os.environ["BUNDLE_CONFIG"]


def prepare(image, is_medical):
    lo, hi = float(image.min()), float(image.max())
    encoded = np.rint((image - lo) / max(hi - lo, 1e-8) * 255).astype(np.uint8)
    rgb = np.repeat(encoded[:, :, None], 3, axis=-1)
    if is_medical:
        rgb = resize(rgb, (INPUT_SIZE, INPUT_SIZE), order=3,
                     preserve_range=True, anti_aliasing=True).astype(np.uint8)
        image = rgb.astype(np.float32)
        image -= image.min()
        image /= max(float(image.max()), 1e-8)
    else:
        image = ResizeLongestSide(INPUT_SIZE).apply_image(rgb)
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))


def load_task(task):
    with h5py.File(DATA / (task + ".h5"), "r") as f:
        img = np.moveaxis(f["test_images"][:].astype(np.float32), 2, 0)
        seg = np.moveaxis(f["test_labels"][:].astype(np.uint8) > 0, 2, 0)
        end = np.asarray(f["patient_info_test"], dtype=np.int64) + 1
    assert img.shape == seg.shape and np.isfinite(img).all()
    start = np.r_[0, end[:-1]]
    assert len(end) and end[-1] == len(img) and (end > start).all()
    case = np.repeat(np.arange(len(end)), end - start)
    positive = np.flatnonzero(seg.any(axis=(1, 2)))
    assert positive.size
    return img, seg, case, positive, len(end)


@torch.inference_mode()
def score_task(model, task, is_medical, executor):
    images, masks, case, positive, num_cases = load_task(task)
    count = np.zeros(num_cases, dtype=np.int64)
    overlap = np.zeros_like(count)
    totals = np.zeros_like(count)
    size = images.shape[1:]
    assert size[0] == size[1]
    t0 = time.monotonic()
    for offset in range(0, len(positive), BATCH):
        idx = positive[offset : offset + BATCH]
        truth = masks[idx]
        boxes = []
        for mask in truth:
            y, x = np.nonzero(mask)
            boxes.append((x.min(), y.min(), x.max() + 1, y.max() + 1))
        boxes = torch.tensor(boxes, device="cuda", dtype=torch.float32) * (INPUT_SIZE / size[0])
        inputs = torch.stack(list(executor.map(lambda i: prepare(images[i], is_medical), idx))).to(
            device="cuda", dtype=torch.float32)
        features = model.image_encoder(inputs if is_medical else model.preprocess(inputs))
        sparse, dense = model.prompt_encoder(points=None, boxes=boxes, masks=None)
        position = model.prompt_encoder.get_dense_pe()
        logits = torch.cat([
            model.mask_decoder(image_embeddings=features[k:k + 1], image_pe=position,
                               sparse_prompt_embeddings=sparse[k:k + 1],
                               dense_prompt_embeddings=dense[k:k + 1], multimask_output=False)[0]
            for k in range(len(idx))
        ])
        if is_medical:
            mask = F.interpolate(logits.sigmoid(), size=size, mode="bilinear", align_corners=False) > 0.5
        else:
            mask = model.postprocess_masks(logits, (INPUT_SIZE, INPUT_SIZE), size) > model.mask_threshold
        pred = mask[:, 0].cpu().numpy()
        np.add.at(count, case[idx], 1)
        np.add.at(overlap, case[idx], (pred & truth).sum(axis=(1, 2)))
        np.add.at(totals, case[idx], pred.sum(axis=(1, 2)) + truth.sum(axis=(1, 2)))
        if (offset // BATCH) % 50 == 0:
            print(json.dumps({"task": task, "scored_slices": offset + len(idx),
                              "target_slices": int(len(positive))}), flush=True)
    included = count > 0
    assert count.sum() == len(positive) and (totals[included] > 0).all()
    per_case = 2 * overlap[included] / totals[included]
    assert (0 <= per_case).all() and (per_case <= 1).all()
    return {"dice": float(per_case.mean()), "cases": int(included.sum()), "all_cases": num_cases,
            "slices": int(len(positive)), "all_slices": len(images),
            "seconds": time.monotonic() - t0}


def main():
    torch.set_num_threads(2)
    assert MODEL in ("A", "B")
    is_medical = MODEL == "B"
    weight = ROOT / "weights" / ("b.pth" if is_medical else "a.pth")
    model = sam_model_registry["vit_b"](checkpoint=str(weight)).eval().cuda()
    print(json.dumps({"event": "ready", "mode": MODEL, "batch": BATCH}), flush=True)
    tasks = {}
    selected = os.environ.get("BUNDLE_TASK")
    assert selected is None or selected in TASKS
    with ThreadPoolExecutor(max_workers=BATCH) as executor:
        for task in (selected,) if selected else TASKS:
            tasks[task] = score_task(model, task, is_medical, executor)
            print(json.dumps({"event": "task_done", "task": task, **tasks[task]}), flush=True)
    result = {"protocol": "frozen weights, model-specific preprocessing, tight ground-truth box oracle",
              "tasks": tasks, "macro_dice": statistics.mean(row["dice"] for row in tasks.values())}
    output = ROOT / f"{MODEL}.json"
    temporary = output.with_suffix(".next")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(output)


if __name__ == "__main__":
    main()
