"""Score all unobserved stage-site pairs, with paired zero-stage outputs."""

from base import *


@torch.no_grad()
def testset(m, s, i):
    x, y, ends = load(i, "test")
    if m == "ted":
        return x.clamp(0.001, 0.99).cuda(), y.cuda(), ends
    # The original evaluator created its DataLoader iterator after seeding.
    agent = architecture()[2]()
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(100000 + s * 10 + i)
        torch.cuda.manual_seed_all(100000 + s * 10 + i)
        z = torch.empty_like(x, device="cuda")
        for j, (a, _) in enumerate(
            DataLoader(TensorDataset(x, y), batch_size=1, shuffle=False, num_workers=0)
        ):
            z[j].copy_(agent.cross_kernel_network(a.cuda())[0])
        assert torch.isfinite(z).all()
    return z, y.cuda(), ends


@torch.no_grad()
def run(m, s):
    out = root / "private" / f"f_{m}_{s}.json"
    if out.exists():
        a = read(out)
        assert a["seed"] == s and a["method"] == m and a["verified"] == 5
        return
    limit()
    saved = read(archive / f"{m}_{s}_test.json")
    assert saved["method"] == m and saved["seed"] == s and saved["split"] == "test"
    assert [len(x) for x in saved["stages"]] == [1, 2, 3, 4, 5, 6]
    verify_initial(s)
    net = make(m, s).cuda()
    runner = Single(net)
    # Cross-kernel inputs are stage-independent once seed and target are fixed.
    ds = {i: testset(m, s, i) for i in range(2, 7)}
    diag = {str(i): score(saved["stages"][i - 1][i - 1]) for i in range(2, 7)}
    base = {}
    ahead = {}
    verified = 0
    for t in range(0, 7):
        if t:
            weights = torch.load(
                folder(m, s) / f"{m}_s{s}_stage{t}.pt", map_location="cpu", weights_only=True
            )
            assert weights["completed_site"] == t and weights["protocol"]["backbone"] == "author"
            assert weights["selection"][str(t)]["epoch"] == saved["epochs"][t - 1]
            net.load_state_dict(weights["model"], strict=True)
            del weights
        for i in range(max(2, t), 7):
            x, y, ends = ds[i]
            pred = runner(x)
            v = counts(pred, y, ends)
            if t == i:
                past = saved["stages"][t - 1][i - 1]
                if v != past:
                    log(seed=s, model=m, site=i, old=score(past), new=score(v), exact=False)
                    raise ValueError("Archived acquisition mismatch")
                verified += 1
            elif t == 0:
                base[str(i)] = v
            else:
                ahead[f"{t}_{i}"] = v
        log(job="forward", seed=s, model=m, stage=t, cells=len(ahead))
    assert (len(base), len(ahead), verified) == (5, 15, 5)
    put(out, dict(method=m, seed=s, verified=verified, initial=base, future=ahead, diag=diag))
    log(done=m, seed=s, peak=round(torch.cuda.max_memory_reserved() / 2**20))


setup()
for seed in seeds:
    run(os.environ["ARM"], seed)
