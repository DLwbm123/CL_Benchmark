"""Two archival U-Net implementations, site loading and patient-level binary Dice."""

import os, sys, json, math, time, random, statistics as st
from pathlib import Path as P
from functools import lru_cache
import h5py, numpy as np, torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

start = time.time()
root = P(os.environ["RUN_DIR"])
exp = P(os.environ["ROOT_PATH"]) / "experiments"
data = P(os.environ.get("DATA_PATH", exp.parent / "data" / "Domain_Prostate"))
ref = P(os.environ.get("REF_PATH", exp.parent / "references" / "20261109_shared_sources"))
code = P(os.environ.get("ADAPTER_PATH", exp / "20261110_alignment_window"))
archive = P(os.environ.get("COUNTS_PATH", exp / "20261212_four" / "private"))
sys.path.insert(0, str(code))
from ted_components import ted_components
from source_components import cauaug_components

seeds = [41, 43, 47, 53, 59]
names = ["BIDMC", "HK", "ISBI", "UCL", "ISBI_1.5", "I2CVB"]


def read(f):
    return json.loads(P(f).read_text())


def put(f, d):
    f = P(f)
    tmp = f.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(d, allow_nan=False) + "\n")
    tmp.replace(f)


def log(**kw):
    print(json.dumps(dict(sec=round(time.time() - start, 2), **kw)), flush=True)


def seed0(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == os.environ["DEVICE_UUID"]
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.205)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    log(
        version=torch.__version__,
        cudnn=torch.backends.cudnn.version(),
        pid=os.getpid(),
        physical=int(os.environ["DEVICE_INDEX"]),
    )


@lru_cache(None)
def architecture():
    ted = ted_components(ref / "TED_DCMIS")[0]
    cau, aug = cauaug_components(ref / "CauAug_DCMIS")
    return ted, cau, aug


def make(m, seed):
    a, b, c = architecture()
    seed0(seed)
    net = (b if m == "cauaug" else a)((1, 256, 256), 2)
    assert sum(x.numel() for x in net.parameters()) == 2313906
    assert not any(
        isinstance(x, torch.nn.modules.dropout._DropoutNd) and x.p > 0 for x in net.modules()
    )
    return net


def verify_initial(seed):
    a = make("ted", seed)
    b = make("cauaug", seed)
    assert list(a.state_dict()) == list(b.state_dict())
    for k, v in a.state_dict().items():
        assert torch.equal(v, b.state_dict()[k])


def folder(m, s):
    return (
        exp / "20261110_alignment_window" / (m + "_author50")
        if s < 47
        else exp / "20261110_unet5_window" / (m + "_author_add3")
    )


@lru_cache(5)
def load(i, part):
    with h5py.File(data / (names[i - 1] + ".h5"), "r") as f:
        x = f[part + "_images"][...]
        y = f[part + "_labels"][...]
        ends = (np.asarray(f["patient_info_" + part][:], dtype=np.int64) + 1).tolist()
    assert (
        x.shape == y.shape
        and x.shape[:2] == (256, 256)
        and np.isfinite(x).all()
        and np.isfinite(y).all()
    )
    assert y.min() >= 0 and y.max() <= 1 and x.shape[2] == ends[-1] and min(np.diff([0] + ends)) > 0
    n = {
        "train": [301, 168, 345, 166, 582, 704],
        "test": [126, 72, 158, 100, 254, 320],
        "val": [94, 48, 75, 52, 130, 192],
    }[part][i - 1]
    assert n == ends[-1]
    if part == "test":
        assert len(ends) == [3, 3, 8, 4, 8, 5][i - 1]
    x = torch.from_numpy(np.ascontiguousarray(np.moveaxis(x, -1, 0), dtype=np.float32)).unsqueeze(1)
    y = torch.from_numpy(np.ascontiguousarray(np.moveaxis(y, -1, 0), dtype=np.uint8))
    lo = x.amin((2, 3), keepdim=True)
    r = x.amax((2, 3), keepdim=True) - lo
    x = torch.where(r > 0, (x - lo) / r.clamp_min(1e-12), 0.0)
    return x, y, ends


def score(rows):
    assert len(rows) > 0
    for t, p, g, n in rows:
        assert g > 0 and 0 <= t <= min(p, g) and n >= p + g - t
    eps = 1e-5
    return st.mean(
        50 * ((2 * t + eps) / (p + g + eps) + (2 * (n - p - g + t) + eps) / (2 * n - p - g + eps))
        for t, p, g, n in rows
    )


def counts(pred, y, ends):
    p = pred.bool()
    g = y.bool()
    assert p.shape == g.shape and len(p) == ends[-1]
    z = torch.stack([(p & g).sum((1, 2)), p.sum((1, 2)), g.sum((1, 2))], 1).cpu().numpy()
    out = [z[l:r].sum(0).tolist() + [(r - l) * 256**2] for l, r in zip([0] + ends, ends)]
    score(out)
    return out


def restore(net, b):
    for k, v in net.named_buffers():
        v.copy_(b[k])


def buffers(net):
    return {k: v.detach().clone() for k, v in net.named_buffers()}


def limit():
    if (root / "limit.json").is_file():
        lim = read(root / "limit.json")
        assert time.time() < lim["deadline"]
        assert (
            sum(f.stat().st_blocks * 512 for f in root.rglob("*") if f.is_file())
            < lim["stop_bytes"]
        )


class Single:
    """Keep per-slice batch statistics. Capture the unchanged forward only."""

    @torch.no_grad()
    def __init__(self, net):
        self.net = net
        net.train()
        self.buf = torch.zeros((1, 1, 256, 256), device="cuda")
        b = buffers(net)
        self.graph = None
        if os.environ.get("GRAPHS", "1") == "1":
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.forward()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.forward()
        restore(net, b)

    def forward(self):
        z = self.net(self.buf)
        if isinstance(z, (tuple, list)):
            z = z[0]
        self.pred = z.argmax(1).to(torch.uint8)
        self.finite = z.isfinite().all()

    @torch.no_grad()
    def __call__(self, x):
        b = buffers(self.net)
        out = torch.empty((len(x), 256, 256), device="cuda", dtype=torch.uint8)
        flag = torch.tensor(True, device="cuda")
        for i in range(len(x)):
            self.buf.copy_(x[i : i + 1])
            if self.graph:
                self.graph.replay()
            else:
                self.forward()
            out[i].copy_(self.pred[0])
            flag.logical_and_(self.finite)
        restore(self.net, b)
        assert flag.item()
        return out
