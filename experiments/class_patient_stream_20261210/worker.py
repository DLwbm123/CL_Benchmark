"""Train the frozen two-way cohort comparison using the benchmark SGD and MiB."""
from argparse import Namespace
import json
import math
import os
from pathlib import Path
import time

import h5py
import numpy as np
import torch

from datasets.seq_mmwhs import SequentialMMWHS
from models import get_model
from utils.conf import set_random_seed

TASK_FILES = ("myo_lv_la", "ra_rv", "ao_pa")
COUNTS = (3, 2, 2)
BATCH = 8


def read_dataset(path, split, read_images=True, read_labels=True):
    with h5py.File(path) as source:
        data = {}
        for item, enabled in (("images", read_images), ("labels", read_labels)):
            if enabled:
                a = source[f"{split}_{item}"][...]
                dtype = np.float32 if item == "images" else np.uint8
                data[item] = torch.from_numpy(np.ascontiguousarray(np.moveaxis(a, -1, 0), dtype=dtype)).cuda()
        data["ends"] = (np.asarray(source[f"patient_info_{split}"], dtype=int) + 1).tolist()
    assert all(len(data[key]) == data["ends"][-1] for key in ("images", "labels") if key in data)
    return data


def training_data(folder, arm, stage, labels_path):
    if arm == "disjoint":
        data = read_dataset(folder / f"{TASK_FILES[stage]}.h5", "train")
        labels = data["labels"]
        shift = sum(COUNTS[:stage])
        assert int(labels.min()) == 0 and int(labels.max()) == COUNTS[stage]
        labels.masked_scatter_(labels > 0, labels[labels > 0] + shift)
    else:
        data = read_dataset(folder / f"{TASK_FILES[0]}.h5", "train", read_labels=False)
        with h5py.File(labels_path) as f:
            full = np.asarray(f["labels"])
        low, high = sum(COUNTS[:stage]), sum(COUNTS[:stage + 1])
        partial = np.where((full > low) & (full <= high), full, 0)
        labels = torch.from_numpy(np.ascontiguousarray(np.moveaxis(partial, -1, 0))).cuda()
    assert len(data["ends"]) == 15 and data["ends"][-1] == len(labels) == 1500
    for y in labels.split(100):
        assert set(y.unique().tolist()) == {0, *range(1 + sum(COUNTS[:stage]), 1 + sum(COUNTS[:stage + 1]))}
    return data["images"].unsqueeze(1), labels


@torch.inference_mode()
def score(net, data, seen):
    """Evaluate 3D Dice per case and class with all seen channels in one argmax."""
    net.eval()
    ends = data["ends"]
    scores = []
    for start, end in zip([0, *ends[:-1]], ends):
        assert end > start
        matrix = torch.zeros(8, 8, dtype=torch.int64, device="cuda")
        for imgs, mask in zip(data["images"][start:end].split(16), data["labels"][start:end].split(16)):
            gt = mask.long()
            gt = torch.where(gt < seen, gt, 0)
            pred = net(imgs.unsqueeze(1))[:, :seen].argmax(1)
            matrix += torch.bincount((gt * 8 + pred).flatten(), minlength=64).reshape(8, 8)
        denominator = matrix.sum(1) + matrix.sum(0)
        dice = (2 * matrix.diag() / denominator.clamp_min(1)).tolist()
        scores.append([d if n else None for d, n in zip(dice[1:seen], denominator.tolist()[1:seen])])
    return scores


def save(net, path):
    temporary = path.with_suffix(".part")
    torch.save(net.state_dict(), temporary)
    temporary.replace(path)


def verify_checkpoint(net, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert all(value.isfinite().all() for value in state.values())
    net.load_state_dict(state, strict=True)


def run(job):
    started = time.monotonic()
    folder = Path(os.environ["BUNDLE_DATA"])
    prior = Path(os.environ["BUNDLE_ANCHOR"])
    root = Path(os.environ["BUNDLE_ROOT"])
    method, arm, seed = (job[key] for key in ("method", "arm", "seed"))
    probe = job.get("probe", False)
    args = Namespace(model=method, GPU_ids="0", baseline_size="mid", multihead=False,
                     lr=0.008, lr_decay_epoch=80, lr_decay_rate=0.5, alpha=1.0, loss_kd=10.0)
    set_random_seed(seed)
    backbone = SequentialMMWHS.get_backbone(args).cuda()
    model = get_model(args, backbone, SequentialMMWHS.get_loss(), None)
    anchor = prior / method / f"{seed:03d}" / "T0_latest.pth"
    verify_checkpoint(model.net, anchor)
    paths = [anchor]
    out = root / job["name"]
    out.mkdir(exist_ok=False)
    model.net.train()
    if method == "mib":
        model.begin_task(SequentialMMWHS)
        model.end_task(SequentialMMWHS)
    stages = []
    for stage in (1, 2):
        images, labels = training_data(folder, arm, stage, root / "labels.private.h5")
        model.current_task = stage
        model.net.train()
        if method == "mib":
            model.begin_task(SequentialMMWHS)
        for group in model.opt.param_groups:
            group["lr"] = args.lr
        schedule = torch.optim.lr_scheduler.StepLR(model.opt, args.lr_decay_epoch, args.lr_decay_rate)
        generator = torch.Generator(device="cuda").manual_seed(seed * 100 + stage)
        head_before = model.net.last.weight.detach().clone()
        training_start = time.monotonic()
        lr_trace = []
        updates = 0
        epochs = 1 if probe else 150
        for epoch in range(epochs):
            lr_trace.append(model.opt.param_groups[0]["lr"])
            permutation = torch.randperm(len(images), generator=generator, device="cuda")
            splits = permutation.split(BATCH)
            if probe:
                splits = splits[:12]
            losses = []
            for idx in splits:
                x, y = images[idx], labels[idx].long()
                loss = model.observe(x, y, x)
                if not math.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                losses.append(loss)
            updates += len(losses)
            schedule.step()
            if probe or epoch == 0 or (epoch + 1) % 10 == 0:
                print(json.dumps({"event": "epoch", "stage": stage + 1, "epoch": epoch + 1,
                                  "updates": updates, "loss": sum(losses) / len(losses),
                                  "elapsed": time.monotonic() - training_start,
                                  "peak_mib": int(torch.cuda.max_memory_allocated() / 2**20)}), flush=True)
        assert updates == (12 if probe else epochs * math.ceil(1500 / BATCH))
        assert lr_trace[0] == args.lr and (probe or lr_trace[79:81] == [0.008, 0.004])
        assert not torch.equal(head_before, model.net.last.weight), "No head update"
        if method == "mib":
            model.end_task(SequentialMMWHS)
        path = out / f"state_{stage + 1}.pt"
        save(model.net, path)
        paths.append(path)
        stages.append({"updates": updates, "epochs": epochs, "seconds": time.monotonic() - training_start})
        del images, labels
    results = []
    if probe:
        # Evaluate held-out validation, using binary visibility for the just-learned region.
        for stage, path in enumerate(paths[1:], 1):
            verify_checkpoint(model.net, path)
            data = read_dataset(folder / f"{TASK_FILES[stage]}.h5", "val")
            raw = data["labels"]
            raw[raw > 0] += sum(COUNTS[:stage])
            case_scores = score(model.net, data, 1 + sum(COUNTS[:stage + 1]))
            assert len(case_scores) == 2 and any(x is not None for x in case_scores[0])
            results.append(case_scores)
            del data
    else:
        heldout = read_dataset(folder / "whole_heart_test.h5", "test")
        for stage, path in enumerate(paths):
            verify_checkpoint(model.net, path)
            case_scores = score(model.net, heldout, 1 + sum(COUNTS[:stage + 1]))
            assert len(case_scores) == 9 and all(len(x) == sum(COUNTS[:stage + 1]) for x in case_scores)
            results.append(case_scores)
    (out / "scores.private.json").write_text(json.dumps(
        {"job": job, "stages": stages, "case_dice": results, "seconds": time.monotonic() - started,
         "peak_mib": int(torch.cuda.max_memory_allocated() / 2**20)}, indent=2))
    print(json.dumps({"event": "completed", "seconds": time.monotonic() - started}), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = True
    run(json.loads(os.environ["BUNDLE_JOB"]))
