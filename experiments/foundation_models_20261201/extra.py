"""Paired online EWC and cumulative rank expansion on the frozen Domain-CL stream."""
import fcntl
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F

import run as core


def task_delta(model):
    suffixes = ("down_q.weight", "up_q.weight", "down_v.weight", "up_v.weight")
    return {name: param for name, param in model.named_parameters()
            if param.requires_grad or name.endswith(suffixes)}


def save_delta(model):
    return {name: param.detach().cpu().clone() for name, param in task_delta(model).items()}


def load_delta(model, saved):
    expected = task_delta(model)
    if expected.keys() != saved.keys() or any(not bool(v.isfinite().all()) for v in saved.values()):
        raise ValueError("Checkpoint does not match the trainable and retained adapters")
    _, unexpected = model.load_state_dict(saved, strict=False)
    if unexpected:
        raise ValueError(f"Unexpected tensors: {unexpected}")


def expand(model, config):
    # Keep sampling aligned with the unexpanded run after new branches are initialized.
    with torch.random.fork_rng(devices=[]):
        for block in model.encoder.blocks:
            previous = block.attn.qkv
            previous.in_features = previous.down_q.in_features
            block.attn.qkv = core.LowRankQKV(previous, config["rank"], config["alpha"]).cuda()


def consolidate(model, data, fisher, gamma):
    """Estimate the project's probability-weighted diagonal at the selected checkpoint."""
    model.eval()
    params = tuple(p for p in model.parameters() if p.requires_grad)
    current = [torch.zeros_like(p) for p in params]
    for x, y in zip(data.x.split(1), data.y.split(1)):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        loss = F.binary_cross_entropy_with_logits(logits[:, 0].float(), y.float())
        grads = torch.autograd.grad(loss, params, allow_unused=True)
        with torch.no_grad():
            probability_weight = loss.detach().exp()
            for estimate, grad in zip(current, grads):
                if grad is not None:
                    estimate.add_(probability_weight * grad.square())
    if fisher is not None:
        for estimate, previous in zip(current, fisher):
            estimate.add_(previous, alpha=gamma)
    mass = sum(info.sum().item() for info in current)
    if not math.isfinite(mass) or mass <= 0:
        raise FloatingPointError("Invalid diagonal Fisher estimate")
    return current, tuple(p.detach().clone() for p in params), mass


def announce(model):
    trainable = {k: p.numel() for k, p in model.named_parameters() if p.requires_grad}
    print(json.dumps({"event": "ready", "gpu": torch.cuda.get_device_name(),
                      "device": int(os.environ["CUDA_VISIBLE_DEVICES"]),
                      "total_params": sum(p.numel() for p in model.parameters()),
                      "trainable_params": sum(trainable.values()), "parameter_tensors": len(trainable)}),
          flush=True)
    return trainable


def train(model, config, output):
    ewc = config["method"] == "D5"
    anchor = torch.load(core.ROOT / config["anchor"] / "s01.pt", weights_only=True, map_location="cpu")
    load_delta(model, anchor["delta"])
    core.save(output / "s01.pt", {"delta": anchor["delta"], "stage": 1, "replay": None})
    original = announce(model)
    if ewc:
        data = core.Data("domain", 0, "train")
        fisher, old_params, mass = consolidate(model, data, None, config["gamma"])
        print(json.dumps({"event": "fisher", "stage": 1, "mass": mass, "slices": len(data.x)}), flush=True)
        del data
    budgets = config["epochs"]
    stages = []
    for stage in range(1, config["stages"]):
        torch.manual_seed(config["seed"] * 1000 + stage)
        phase_start = time.monotonic()
        data = core.Data("domain", stage, "train")
        validation = core.Data("domain", stage, "val")
        if not ewc:
            if config.get("max_steps"):
                model.eval()
                with torch.no_grad():
                    previous = model(data.x[:1])
                    expand(model, config)
                    torch.testing.assert_close(model(data.x[:1]), previous, rtol=1e-5, atol=1e-5)
            else:
                expand(model, config)
        params = tuple(p for p in model.parameters() if p.requires_grad)
        if ewc:
            assert len(params) == len(fisher) == len(old_params)
        optimizer = core.optimization(model, config)
        schedule = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[max(1, round(budgets * (80 / 150)))], gamma=0.5)
        best, selection, best_epoch = -math.inf, None, None
        steps, penalty_total = 0, 0.0
        torch.cuda.reset_peak_memory_stats()
        for epoch in range(1, budgets + 1):
            model.train()
            tick = time.monotonic()
            total = 0.0
            for indices in torch.randperm(len(data.x)).split(config["batch"]):
                if config.get("max_steps") and steps >= config["max_steps"]:
                    break
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(data.x[indices])
                loss = F.binary_cross_entropy_with_logits(logits[:, 0].float(), data.y[indices].float())
                if ewc:
                    penalty = sum((f * (p - a).square()).sum() for p, a, f in zip(params, old_params, fisher))
                    loss = loss + config["ewc_lambda"] * penalty
                    penalty_total += penalty.detach().item()
                if not bool(loss.isfinite()):
                    raise FloatingPointError(f"Non-finite loss stage {stage + 1} step {steps}")
                loss.backward()
                if steps == 0:
                    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
                    grads = [p.grad for p in params if p.grad is not None]
                    assert grads and all(bool(g.isfinite().all()) for g in grads)
                    print(json.dumps({"event":"first_step","stage":stage+1,"loss":loss.item()}), flush=True)
                optimizer.step()
                total += loss.detach().item()
                steps += 1
            metric = core.evaluate(model, validation, 2, [1], config["eval_batch"])["score"]
            if metric is None or not math.isfinite(metric):
                raise FloatingPointError("Current-domain validation invalid")
            if metric > best:
                best, selection, best_epoch = metric, save_delta(model), epoch
            print(json.dumps({"event":"epoch","stage":stage+1,"epoch":epoch,"steps":steps,
                              "sum_loss":total,"val":metric,"seconds":time.monotonic()-tick}), flush=True)
            schedule.step()
        load_delta(model, selection)
        if not ewc and config.get("max_steps"):
            branch = model.encoder.blocks[0].attn.qkv
            if not any(bool(layer.weight.ne(0).any()) for layer in (branch.up_q, branch.up_v)):
                raise RuntimeError("New adapter did not learn")
        if ewc and penalty_total <= 0:
            raise RuntimeError("EWC penalty did not contribute")
        if ewc and stage + 1 < config["stages"]:
            fisher, old_params, mass = consolidate(model, data, fisher, config["gamma"])
            print(json.dumps({"event":"fisher","stage":stage+1,"mass":mass,"slices":len(data.x)}), flush=True)
        stage_record = {
            "stage": stage + 1, "name": data.name, "selected_epoch": best_epoch, "val": best,
            "steps": steps, "replay_draws": 0, "replay_unique_by_origin": [],
            "train_slices": len(data.x), "val_slices": len(validation.x), "teacher": False,
            "elapsed_seconds": time.monotonic() - phase_start,
            "gpu_peak_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            "total_params": sum(p.numel() for p in model.parameters()),
            "trainable_params": sum(p.numel() for p in params),
            "ewc_penalty_total": penalty_total, "adapter_count": 1 if ewc else stage + 1,
        }
        core.save(output / f"s{stage + 1:02}.pt", {"delta": selection, "stage": stage + 1, "replay": None})
        stages.append(stage_record)
        print(json.dumps({"event":"stage_done",**stage_record}), flush=True)
        del data, validation, optimizer, schedule
        torch.cuda.empty_cache()
    (output / "summary.json").write_text(json.dumps({"trainable":original, "stages":stages}, indent=2))


def evaluate_all(model, config, output):
    heldout = [core.Data("domain", i, "test") for i in range(6)]

    def row():
        return [core.evaluate(model, data, 2, [1], config["eval_batch"], profile=True)
                for data in heldout]

    matrix = {"initial": row()}
    for stage in range(6):
        if config["method"] == "D6" and stage > 0:
            expand(model, config)
        checkpoint = torch.load(output / f"s{stage+1:02}.pt", weights_only=True, map_location="cpu")
        load_delta(model, checkpoint["delta"])
        matrix[str(stage+1)] = row()
    (output / "test.private.json").write_text(json.dumps(matrix, indent=2))
    print(json.dumps({"event":"test_done"}), flush=True)


def release_formal_queue(config, output):
    # Promote only completed development preflights, with fixed configurations.
    with (core.ROOT / "extensions.lock").open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        method = config["method"]
        records = json.loads((output / "summary.json").read_text())["stages"]
        assert len(records) == 1 and (output / "s02.pt").is_file()
        stage = records[0]
        assert stage["steps"] == 12 and stage["stage"] == 2
        if method == "D5":
            assert stage["ewc_penalty_total"] > 0 and stage["adapter_count"] == 1
        else:
            assert stage["adapter_count"] == 2
        manifest = core.ROOT / "more_additions.json"
        additions = json.loads(manifest.read_text())
        frozen = json.loads((core.ROOT / "extension_plan.json").read_text())[method]
        for gpu, configs in frozen.items():
            additions.setdefault(gpu, []).extend(configs)
        keys = [row["key"] for lane in additions.values() for row in lane]
        assert len(keys) == len(set(keys))
        temporary = manifest.with_suffix(".update")
        temporary.write_text(json.dumps(additions, indent=2))
        temporary.replace(manifest)
        print(json.dumps({"event": "formal_queue_ready", "method": method, "seeds": [1,2,3,4,5]}), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    cfg = json.loads(os.environ["BUNDLE_CONFIG"])
    assert cfg["method"] in ("D5", "D6") and cfg.get("anchor")
    target = Path(cfg["output"])
    target.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    network = core.Model("D3", cfg["rank"], cfg["alpha"]).cuda()
    if cfg.get("test"):
        evaluate_all(network, cfg, target)
    else:
        train(network, cfg, target)
        if cfg.get("promote"):
            release_formal_queue(cfg, target)
