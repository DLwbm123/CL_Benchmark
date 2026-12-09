"""Train paired foundation-model comparisons on the existing 256-pixel streams."""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path.cwd()
DATA = Path(os.environ["BUNDLE_DATA"])
sys.path.insert(0, str(ROOT / "vendor"))
sys.path.insert(0, os.environ["REFERENCE_CODE"])
from segment_anything import sam_model_registry
from models.utils.loss import UnbiasedCrossEntropy, UnbiasedKnowledgeDistillationLoss

FILES = {
    "organ": ("Task_incre", ("UtahI", "UCL", "Lits", "brain")),
    "domain": ("Domain_Prostate", ("ISBI", "ISBI_1.5", "I2CVB", "UCL", "BIDMC", "HK")),
    "class": ("MMWHS", ("myo_lv_la", "ra_rv", "ao_pa")),
}
CLASS_COUNTS = (3, 2, 2)
SIZE = 256


class LowRankQKV(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base.requires_grad_(False)
        width = base.in_features
        self.down_q = nn.Linear(width, rank, bias=False)
        self.up_q = nn.Linear(rank, width, bias=False)
        self.down_v = nn.Linear(width, rank, bias=False)
        self.up_v = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.up_q.weight)
        nn.init.zeros_(self.up_v.weight)
        self.scale = alpha / rank

    def forward(self, x):
        q, k, v = self.base(x).chunk(3, dim=-1)
        q = q + self.scale * self.up_q(self.down_q(x))
        v = v + self.scale * self.up_v(self.down_v(x))
        return torch.cat((q, k, v), dim=-1)


class TaskDecoders(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.heads = nn.ModuleList(deepcopy(base) for _ in FILES["organ"][1])
        self.select(0)

    def select(self, task):
        self.active = task
        for index, head in enumerate(self.heads):
            head.zero_grad(set_to_none=True)
            head.requires_grad_(index == task)
            head.iou_prediction_head.requires_grad_(False)

    def forward(self, **kwargs):
        return self.heads[self.active](**kwargs)


class Model(nn.Module):
    def __init__(self, method, rank, alpha, scenario=None):
        super().__init__()
        self.organ = scenario == "organ"
        self.domain = self.organ or method.startswith("D")
        weights = ROOT / "weights" / "b.pth"
        source = sam_model_registry["vit_b"]()
        source.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        self.encoder = source.image_encoder.requires_grad_(method in ("D1", "O1"))
        absolute = self.encoder.pos_embed.detach().permute(0, 3, 1, 2)
        resized = F.interpolate(absolute, size=(16, 16), mode="bicubic", align_corners=False)
        self.encoder.pos_embed = nn.Parameter(resized.permute(0, 2, 3, 1).contiguous(),
                                              requires_grad=method in ("D1", "O1"))

        if self.domain:
            self.head = source.mask_decoder
            # Only the first mask is read and its supervised loss has no IoU target.
            self.head.iou_prediction_head.requires_grad_(False)
            if self.organ:
                self.head = TaskDecoders(self.head)
            self.prompt = source.prompt_encoder.requires_grad_(False)
            self.prompt.input_image_size = (SIZE, SIZE)
            self.prompt.image_embedding_size = (16, 16)
            self.register_buffer("mean", source.pixel_mean.detach())
            self.register_buffer("std", source.pixel_std.detach())
        else:
            self.head = nn.Sequential(
                nn.Conv2d(256, 128, 3, padding=1),
                nn.GroupNorm(8, 128),
                nn.GELU(),
                nn.ConvTranspose2d(128, 64, 2, stride=2),
                nn.GroupNorm(8, 64),
                nn.GELU(),
                nn.ConvTranspose2d(64, 32, 2, stride=2),
                nn.GroupNorm(8, 32),
                nn.GELU(),
                nn.Conv2d(32, 8, 1),
            )

        if method in ("M1", "M2", "M3"):
            for block in self.encoder.blocks:
                block.attn.qkv = LowRankQKV(block.attn.qkv, rank, alpha)

    def forward(self, images, replay_tasks=()):
        x = images.unsqueeze(1)
        lo, hi = x.amin((2, 3), keepdim=True), x.amax((2, 3), keepdim=True)
        x = ((x - lo) / (hi - lo).clamp_min(1e-6)).expand(-1, 3, -1, -1)
        if self.domain:
            x = (255 * x - self.mean) / self.std
        embeddings = self.encoder(x)
        if not self.domain:
            return F.interpolate(self.head(embeddings), (SIZE, SIZE),
                                 mode="bilinear", align_corners=False)
        with torch.no_grad():
            sparse, dense = self.prompt(points=None, boxes=None, masks=None)
            position = self.prompt.get_dense_pe()
        tasks = [self.head.active] * (len(images) - len(replay_tasks)) + list(replay_tasks)
        masks = [
            self.head.heads[task](image_embeddings=embedding[None], image_pe=position,
                                  sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                                  multimask_output=False)[0]
            for embedding, task in zip(embeddings, tasks)
        ]
        return F.interpolate(torch.cat(masks), (SIZE, SIZE),
                             mode="bilinear", align_corners=False)


class Data:
    def __init__(self, scenario, stage, split, whole=False):
        folder, files = FILES[scenario]
        name = "whole_heart_test" if whole else files[stage]
        with h5py.File(DATA / folder / (name + ".h5"), "r") as f:
            images = f[split + "_images"][...].astype(np.float32, copy=False)
            labels = f[split + "_labels"][...]
            if scenario == "organ" and split == "train":
                # The benchmark trains on slices without using patient boundaries.
                ends = np.array([images.shape[-1]], dtype=np.int64)
            else:
                ends = np.asarray(f["patient_info_" + split], dtype=np.int64) + 1
        if images.shape != labels.shape or images.shape[:2] != (SIZE, SIZE):
            raise ValueError(f"Invalid shape in {name} {split}")
        if not np.all(np.isfinite(images)) or not np.all(np.isfinite(labels)):
            raise ValueError(f"Non-finite data in {name} {split}")
        if len(ends) == 0 or ends[-1] != images.shape[-1] or np.any(np.diff(np.r_[0, ends]) <= 0):
            raise ValueError(f"Invalid block boundaries in {name} {split}")
        # Keep the integer conversion used by the benchmark loader.
        max_label = (7 if whole else CLASS_COUNTS[stage]) if scenario == "class" else 1
        if labels.min() < 0 or labels.max() >= max_label + 1:
            raise ValueError(f"Unexpected label values in {name} {split}")
        masks = labels.astype(np.uint8)
        shift = sum(CLASS_COUNTS[:stage]) if scenario == "class" and not whole else 0
        masks[masks > 0] += shift
        self.x = torch.from_numpy(np.ascontiguousarray(np.moveaxis(images, 2, 0))).cuda()
        self.y = torch.from_numpy(np.ascontiguousarray(np.moveaxis(masks, 2, 0))).cuda()
        self.blocks = list(zip(np.r_[0, ends[:-1]].tolist(), ends.tolist()))
        self.name = name


class Replay:
    """Reservoir with provenance for unique replay counts and exact phase-one branching."""
    def __init__(self, seed):
        self.rng = np.random.default_rng(20_000 + seed)
        self.slots = []
        self.seen = 0
        self.used = set()

    def add(self, data, stage, indices):
        for index in indices:
            slot = int(self.rng.integers(self.seen + 1))
            self.seen += 1
            if slot < 32:
                item = (stage, index, data.x[index].cpu(), data.y[index].cpu())
                if self.seen <= 32:
                    self.slots.append(item)
                else:
                    self.slots[slot] = item

    def sample(self, count, current_stage):
        slots = self.rng.choice(len(self.slots), size=min(count, len(self.slots)), replace=False)
        items = [self.slots[int(i)] for i in slots]
        self.used.update((stage, index) for stage, index, _, _ in items if stage < current_stage)
        images = torch.stack([item[2] for item in items]).cuda()
        masks = torch.stack([item[3] for item in items]).cuda()
        return images, masks, [item[0] for item in items]

    def restore(self, state):
        self.slots = state["slots"]
        self.seen = state["seen"]
        self.rng.bit_generator.state = state["rng"]

    def state(self):
        return {"slots": self.slots, "seen": self.seen, "rng": self.rng.bit_generator.state}


def save(path, payload):
    tmp = path.with_suffix(".part")
    torch.save(payload, tmp)
    tmp.replace(path)


def checkpoint_parameters(model):
    for name, param in model.named_parameters():
        if param.requires_grad or (model.organ and name.startswith("head.")):
            yield name, param


def delta(model):
    return {name: param.detach().cpu().clone() for name, param in checkpoint_parameters(model)}


def restore(model, state):
    expected = {name for name, _ in checkpoint_parameters(model)}
    if set(state) != expected or any(not value.isfinite().all() for value in state.values()):
        raise ValueError("Invalid checkpoint parameters")
    _, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise ValueError(f"Unexpected checkpoint parameters: {unexpected}")


@torch.inference_mode()
def evaluate(model, data, seen, classes, batch, profile=False):
    model.eval()
    blocks = []
    confusion = torch.zeros(8, 8, dtype=torch.int64, device="cuda") if not model.domain else None
    torch.cuda.synchronize()
    started = time.monotonic()
    timings = []
    for start, end in data.blocks:
        intersection = torch.zeros(len(classes), device="cuda")
        count = torch.zeros_like(intersection)
        for a in range(start, end, batch):
            b = min(a + batch, end)
            if profile:
                begin = torch.cuda.Event(enable_timing=True)
                finish = torch.cuda.Event(enable_timing=True)
                begin.record()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(data.x[a:b])
            if profile:
                finish.record()
                timings.append((begin, finish))
            prediction = ((out[:, 0] > 0).long() if model.domain
                          else out[:, :seen].argmax(dim=1))
            truth = data.y[a:b]
            if confusion is not None:
                codes = (8 * truth.long() + prediction).reshape(-1)
                confusion += torch.bincount(codes, minlength=64).reshape(8, 8)
            for i, label in enumerate(classes):
                predicted, target = prediction.eq(label), truth.eq(label)
                intersection[i] += (predicted & target).sum()
                count[i] += predicted.sum() + target.sum()
        values = (2 * intersection / count.clamp_min(1)).tolist()
        blocks.append([value if n > 0 else None for value, n in zip(values, count.tolist())])
    by_class = []
    for values in zip(*blocks):
        valid = [x for x in values if x is not None]
        by_class.append(sum(valid) / len(valid) if valid else None)
    scores = [d for d in by_class if d is not None]
    torch.cuda.synchronize()
    result = {"score": sum(scores) / len(scores) if scores else None,
              "classes": by_class, "blocks": blocks,
              "elapsed_seconds": time.monotonic() - started}
    if profile:
        result["inference_ms_per_slice"] = sum(a.elapsed_time(b) for a, b in timings) / len(data.x)
    if confusion is not None:
        result["confusion"] = confusion.tolist()
    return result


def optimization(model, config):
    encoder = [p for p in model.encoder.parameters() if p.requires_grad]
    head = [p for p in model.head.parameters() if p.requires_grad]
    assert head and (len(encoder) > 0) == (config["method"] not in ("D2", "C1"))
    groups = [{"params": head, "lr": config["head_lr"]}]
    if encoder:
        groups.append({"params": encoder, "lr": config["encoder_lr"]})
    return torch.optim.AdamW(groups, weight_decay=config["weight_decay"])


def visible_classes(scenario, stage):
    if scenario in ("domain", "organ"):
        return 1, 2, [1]
    start = 1 + sum(CLASS_COUNTS[:stage])
    end = start + CLASS_COUNTS[stage]
    return start, end, list(range(start, end))


def consolidate(model, data, parameters, fisher, gamma, limit):
    """Accumulate a diagonal empirical Fisher for the shared LoRA weights."""
    model.eval()
    estimates = [torch.zeros_like(parameter) for parameter in parameters]
    for x, y in zip(data.x[:limit].split(1), data.y[:limit].split(1)):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        loss = F.binary_cross_entropy_with_logits(logits[:, 0].float(), y.float())
        gradients = torch.autograd.grad(loss, parameters)
        for estimate, gradient in zip(estimates, gradients):
            estimate.add_(gradient.detach().square())
    if fisher is not None:
        for estimate, previous in zip(estimates, fisher):
            estimate.add_(previous, alpha=gamma)
    mass = sum(estimate.sum().item() for estimate in estimates)
    if not math.isfinite(mass) or mass <= 0:
        raise FloatingPointError("Invalid diagonal Fisher estimate")
    return estimates, [parameter.detach().clone() for parameter in parameters], mass


def train(config, output):
    seed, method = config["seed"], config["method"]
    scenario = config.get("scenario") or ("domain" if method.startswith("D") else "class")
    torch.manual_seed(seed)
    model = Model(method, config["rank"], config["alpha"], scenario).cuda()
    gpu = torch.cuda.get_device_name()
    trainable = {k: p.numel() for k, p in model.named_parameters() if p.requires_grad}
    print(json.dumps({"event": "ready", "gpu": gpu, "device": int(os.environ["CUDA_VISIBLE_DEVICES"]),
                      "total_params": sum(p.numel() for p in model.parameters()),
                      "trainable_params": sum(trainable.values()), "parameter_tensors": len(trainable)}),
          flush=True)
    batch, budget = config["batch"], config["epochs"]
    replay = Replay(seed) if method in ("M1", "M2") else None
    shared = tuple(p for p in model.encoder.parameters() if p.requires_grad)
    fisher = reference = None
    kd = UnbiasedKnowledgeDistillationLoss(alpha=1.0)
    stage_start = 0
    if config.get("anchor"):
        anchor = torch.load(ROOT / config["anchor"] / "s01.pt", weights_only=True, map_location="cpu")
        restore(model, anchor["delta"])
        if method == "M2":
            replay.restore(anchor["replay"])
        (output / "s01.pt").hardlink_to(ROOT / config["anchor"] / "s01.pt")
        if method == "M3":
            data = Data(scenario, 0, "train")
            fisher, reference, mass = consolidate(model, data, shared, None, config["gamma"], config["fisher_limit"])
            print(json.dumps({"event": "fisher", "stage": 1, "mass": mass}), flush=True)
            del data
        stage_start = 1
    history = anchor["history"] if stage_start else []
    for stage in range(stage_start, config["stages"]):
        torch.manual_seed(seed * 1000 + stage)
        phase_start = time.monotonic()
        train_data = Data(scenario, stage, "train")
        validation = Data(scenario, stage, "val")
        old, seen, classes = visible_classes(scenario, stage)
        if model.organ:
            model.head.select(stage)
        optimizer = optimization(model, config)
        schedule = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[max(1, round(budget * (80 / 150)))], gamma=0.5)
        teacher = deepcopy(model).eval().requires_grad_(False) if method == "C3" and stage > 0 else None
        criterion = UnbiasedCrossEntropy(old_cl=old) if teacher is not None else None
        best, best_state, best_epoch = -math.inf, None, None
        total_steps, replay_draws = 0, 0
        penalty_total = 0.0
        torch.cuda.reset_peak_memory_stats()
        future_head = None
        if scenario == "class" and seen < 8:
            last = model.head[-1]
            future_head = (last.weight[seen:].detach().clone(), last.bias[seen:].detach().clone())
        for epoch in range(1, budget + 1):
            model.train()
            epoch_start = time.monotonic()
            aggregate = 0.0
            for indices in torch.randperm(len(train_data.x)).split(batch):
                if config.get("max_steps") and total_steps >= config["max_steps"]:
                    break
                imgs, masks = train_data.x[indices], train_data.y[indices]
                replay_tasks = ()
                if method == "M2" and stage > 0:
                    rx, ry, replay_tasks = replay.sample(config["replay_batch"], stage)
                    imgs, masks = torch.cat((imgs, rx)), torch.cat((masks, ry))
                    replay_draws += len(rx)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(imgs, replay_tasks)
                    if teacher is not None:
                        with torch.no_grad():
                            previous = teacher(imgs)[:, :old]
                logits = logits.float()
                if scenario in ("domain", "organ"):
                    loss = F.binary_cross_entropy_with_logits(logits[:, 0], masks.float())
                elif teacher is None:
                    loss = F.cross_entropy(logits[:, :seen], masks.long())
                else:
                    loss = criterion(logits[:, :seen], masks.long())
                    loss = loss + config["kd_weight"] * kd(logits[:, :seen], previous.float())
                if fisher is not None:
                    penalty = sum((estimate * (value - anchor_value).square()).sum()
                                  for estimate, value, anchor_value in zip(fisher, shared, reference))
                    loss = loss + config["ewc_lambda"] * penalty
                    penalty_total += penalty.detach().item()
                if not bool(loss.isfinite()):
                    raise FloatingPointError(f"Non-finite loss at stage {stage + 1} step {total_steps}")
                loss.backward()
                # Verification also runs on the first update of every production stage.
                if total_steps == 0:
                    if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
                        raise RuntimeError("Frozen parameter received a gradient")
                    accounted = [(k, p.grad) for k, p in model.named_parameters() if p.grad is not None]
                    if not accounted or not all(bool(g.isfinite().all()) for _, g in accounted):
                        raise FloatingPointError("Invalid gradients")
                    if not any(bool(g.ne(0).any()) for _, g in accounted):
                        raise RuntimeError("No non-zero gradient on the first update")
                optimizer.step()
                if future_head is not None:
                    with torch.no_grad():
                        last.weight[seen:].copy_(future_head[0])
                        last.bias[seen:].copy_(future_head[1])
                if method == "M2" or (method == "M1" and stage == 0):
                    replay.add(train_data, stage, indices.tolist())
                aggregate += loss.item()
                total_steps += 1
                if total_steps == 1:
                    print(json.dumps({"event": "first_step", "stage": stage + 1, "loss": loss.item(),
                                      "replay_draws": replay_draws, "teacher": teacher is not None}), flush=True)
            train_seconds = time.monotonic() - epoch_start
            record = evaluate(model, validation, seen, classes, config["eval_batch"])
            score = record["score"]
            if score is None or not math.isfinite(score):
                raise RuntimeError(f"Invalid metric for validation stage {stage + 1}")
            if score > best:
                best, best_state, best_epoch = score, delta(model), epoch
            print(json.dumps({"event": "epoch", "stage": stage + 1, "epoch": epoch, "steps": total_steps,
                              "sum_loss": aggregate, "val": score, "seconds": time.monotonic() - epoch_start,
                              "train_seconds": train_seconds, "val_seconds": record["elapsed_seconds"],
                              "train_slices": len(train_data.x), "val_slices": len(validation.x),
                              "gpu_peak_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1)}), flush=True)
            schedule.step()
        restore(model, best_state)
        summary = {"stage": stage + 1, "name": train_data.name, "selected_epoch": best_epoch,
                   "val": best, "steps": total_steps, "replay_draws": replay_draws,
                   "train_slices": len(train_data.x), "val_slices": len(validation.x),
                   "replay_unique_by_origin": ([sum(s == i for s, _ in replay.used)
                                                for i in range(stage + 1)] if replay else []),
                   "teacher": teacher is not None, "elapsed_seconds": time.monotonic() - phase_start,
                   "gpu_peak_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1)}
        if method == "M2" and stage > 0 and replay_draws == 0:
            raise RuntimeError("ER did not sample the reservoir")
        if method == "M3":
            if penalty_total <= 0:
                raise RuntimeError("EWC penalty did not contribute")
            if stage + 1 < config["stages"]:
                fisher, reference, mass = consolidate(
                    model, train_data, shared, fisher, config["gamma"], config["fisher_limit"])
                summary["fisher_mass"] = mass
        summary["ewc_penalty_total"] = penalty_total
        history.append(summary)
        payload = {"delta": best_state, "stage": stage + 1}
        if method == "M1" and stage == 0:
            payload.update(replay=replay.state(), history=history)
        save(output / f"s{stage + 1:02}.pt", payload)
        if teacher is not None:
            del teacher
        del train_data, validation, optimizer, schedule
        torch.cuda.empty_cache()
        print(json.dumps({"event": "stage_done", **summary}), flush=True)
    if method == "M2" and not any(history[-1]["replay_unique_by_origin"]):
        raise RuntimeError("ER did not revisit an earlier task")
    if method == "C3" and not history[-1]["teacher"]:
        raise RuntimeError("Distillation was not exercised")
    (output / "summary.json").write_text(json.dumps({"trainable": trainable, "stages": history}, indent=2))


def test(config, output):
    """Evaluate a completed sequence only after the formal configuration has frozen."""
    method = config["method"]
    scenario = config.get("scenario") or ("domain" if method.startswith("D") else "class")
    torch.manual_seed(config["seed"])
    model = Model(method, config["rank"], config["alpha"], scenario).cuda()
    batches = config["eval_batch"]
    results = {}
    if model.organ:
        split = "val" if config.get("preflight") else "test"
        heldout = [Data(scenario, i, split) for i in range(config["stages"])]
        for stage in range(len(heldout)):
            ckpt = torch.load(output / f"s{stage + 1:02}.pt", weights_only=True, map_location="cpu")
            restore(model, ckpt["delta"])
            row = []
            for task, data in enumerate(heldout[:stage + 1]):
                model.head.select(task)
                row.append(evaluate(model, data, 2, [1], batches, profile=True))
            results[str(stage + 1)] = row
    elif model.domain:
        heldout = [Data(scenario, i, "test") for i in range(6)]
        results["initial"] = [evaluate(model, data, 2, [1], batches, profile=True) for data in heldout]
        for stage in range(6):
            ckpt = torch.load(output / f"s{stage + 1:02}.pt", weights_only=True, map_location="cpu")
            restore(model, ckpt["delta"])
            results[str(stage + 1)] = [evaluate(model, data, 2, [1], batches, profile=True) for data in heldout]
    else:
        heldout = Data(scenario, 0, "test", whole=True)
        for stage in range(3):
            ckpt = torch.load(output / f"s{stage + 1:02}.pt", weights_only=True, map_location="cpu")
            restore(model, ckpt["delta"])
            _, seen, _ = visible_classes(scenario, stage)
            results[str(stage + 1)] = evaluate(model, heldout, seen, list(range(1, seen)), batches, profile=True)
    prefix = "val" if config.get("preflight") else "test"
    (output / f"{prefix}.private.json").write_text(json.dumps(results, indent=2))
    print(json.dumps({"event": f"{prefix}_done"}), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    config = json.loads(os.environ["BUNDLE_CONFIG"])
    output = ROOT / config["output"]
    output.mkdir(parents=True, exist_ok=True)
    if config.get("test"):
        test(config, output)
    else:
        train(config, output)
