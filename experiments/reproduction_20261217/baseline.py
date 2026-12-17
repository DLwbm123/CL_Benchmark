"""Sequential Class-CL training and scoring from the fixed three-stage split."""
import json
import os
import random
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from prepare import TASKS, WHOLE
from rebuild import STRUCTURES, class_scores

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from backbone.ResUnet import resunet32

OFFSET = (0, 3, 5)
LIMIT = (4, 6, 8)


def model():
    net = resunet32("mid")
    net.last = nn.Conv2d(net.last.in_channels, 8, 1, bias=False)
    return net


def dataset(folder, task, part):
    whole = task == 3
    name = WHOLE if whole else TASKS[task]
    depth = 150 if whole else 100
    cases = {"train": 15, "val": 2, "test": 9}[part]
    with h5py.File(folder / f"{name}.h5", "r") as f:
        ends = f["patient_info_" + part][:]
        if not np.array_equal(ends + 1, depth * np.arange(1, cases + 1)):
            raise ValueError("Invalid patient boundaries")
        x = f[part + "_images"][:].transpose(2, 0, 1)
        y = f[part + "_labels"][:].transpose(2, 0, 1)
    if x.shape != (cases * depth, 256, 256) or x.shape != y.shape:
        raise ValueError("Unexpected dimensions")
    n = 8 if whole else LIMIT[task] - OFFSET[task]
    if not np.isfinite(x).all() or not np.isin(y, np.arange(n)).all():
        raise ValueError("Invalid labels or image values")
    x = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).unsqueeze(1)
    y = torch.from_numpy(np.ascontiguousarray(y, dtype=np.uint8))
    if part == "train":
        y[y > 0] += OFFSET[task]
    return TensorDataset(x, y)


def readout(logits, target, task, stage):
    if task == 3:
        n = LIMIT[stage]
        return logits[:, :n].argmax(1), torch.where(target < n, target, 0), n
    n = LIMIT[task]
    pred = (logits[:, :n].argmax(1) - OFFSET[task]).clamp_min(0)
    return pred, target, n - OFFSET[task]


def counts(pred, target, n):
    # Per slice and class: intersection, predicted pixels, reference pixels.
    parts = []
    for c in range(n):
        p, g = pred == c, target == c
        parts.append(torch.stack([(p & g).sum((1, 2)), p.sum((1, 2)), g.sum((1, 2))], 1))
    return torch.stack(parts, 1)


def summarize(stats, depth, whole):
    a = stats.reshape(-1, depth, stats.shape[1], 3).astype(np.float64)
    denom = a[..., 1:].sum(-1)
    num = 2 * a[..., 0]
    if (a[:, :, 1:, 2].sum(1) == 0).any():
        raise ValueError("Missing annotated foreground in a patient volume")
    eps = 1e-5
    if not whole:
        return float(100 * ((num.sum(1) + eps) / (denom.sum(1) + eps)).mean())
    vol = num.sum(1) / denom.sum(1)
    fg = 100 * vol[:, 1:].mean(0)
    result = {"structures": dict(zip(STRUCTURES, fg.tolist()))}
    if vol.shape[1] == 8:
        sl = (num + eps) / (denom + eps)
        valid = denom[:, :, 1:] > 0
        nonempty = (sl[:, :, 1:] * valid).sum(1) / valid.sum(1)
        result.update(wcd=float(100 * sl.mean()), sfg=float(100 * sl[:, :, 1:].mean()),
                      nemp=float(100 * nonempty.mean()), fg=float(fg.mean()))
    return result


@torch.inference_mode()
def score(net, ds, device, task, stage):
    net.eval()
    batches = []
    for x, target in DataLoader(ds, batch_size=12, shuffle=False):
        logits = net(x.to(device))
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite network output")
        pred, labels, n = readout(logits, target.to(device), task, stage)
        batches.append(counts(pred, labels, n).cpu())
    return summarize(torch.cat(batches).numpy(), 150 if task == 3 else 100, task == 3)


def fit_epoch(net, loader, optimizer, device):
    net.train()
    for x, y in loader:
        optimizer.zero_grad(set_to_none=True)
        logits = net(x.to(device))
        loss = nn.functional.cross_entropy(logits, y.to(device, dtype=torch.long))
        if not torch.isfinite(loss):
            raise ValueError("Non-finite loss")
        loss.backward()
        optimizer.step()


def train(net, data, out, device):
    validation = [dataset(data, i, "val") for i in range(3)]
    # The original loop iterated all three validation loaders before stage 1
    # and after each stage. Their scores never determine the checkpoint.
    def validate():
        return [score(net, v, device, i, i) for i, v in enumerate(validation)]
    history = [validate()]
    for i in range(3):
        loader = DataLoader(dataset(data, i, "train"), batch_size=8, shuffle=True)
        opt = torch.optim.SGD(net.parameters(), lr=0.008)
        scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=80, gamma=0.5)
        for _ in range(150):
            fit_epoch(net, loader, opt, device)
            scheduler.step()
        torch.save(net.state_dict(), out / f"T{i}_latest.pth")
        history.append(validate())
        print(f"Stage {i + 1} completed", flush=True)
    (out / "validation.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf8")


def evaluate(net, data, weights, seed, device):
    stages, joint = [], []
    whole = dataset(data, 3, "test")
    for t in range(3):
        state = torch.load(weights / f"T{t}_latest.pth", map_location="cpu", weights_only=True)
        net.load_state_dict(state, strict=True)
        stages.append([score(net, dataset(data, j, "test"), device, j, t) for j in range(t + 1)])
        joint.append(score(net, whole, device, 3, t))
    return dict(seed=seed, task_scores=stages, joint=joint, **class_scores(stages, seed),
                WCD=joint[2]["wcd"], FG7=joint[2]["fg"], MPE=0, DRR=0)


def main():
    os.umask(0o077)
    data, out = Path(os.environ["DATA_DIR"]), Path(os.environ["RUN_DIR"])
    seed = int(os.environ["SEED"])
    if seed not in range(1, 6):
        raise ValueError("Use a study seed in 1..5")
    checkpoint = os.environ.get("CHECKPOINT_DIR")
    if not checkpoint and os.environ.get("TRAIN") != "1":
        raise ValueError("Specify CHECKPOINT_DIR for scoring or set TRAIN=1 for a new run")
    if checkpoint and os.environ.get("TRAIN") == "1":
        raise ValueError("Choose one mode")
    device = torch.device(os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    net = model().to(device)
    out.mkdir(parents=True, exist_ok=False)
    if not checkpoint:
        train(net, data, out, device)
    result = evaluate(net, data, Path(checkpoint) if checkpoint else out, seed, device)
    result.update(torch_version=str(torch.__version__), device_type=device.type)
    (out / "metrics.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n",
                                      encoding="utf8")
    print("Saved metrics.json")


if __name__ == "__main__":
    main()
