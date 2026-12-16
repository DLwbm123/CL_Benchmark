"""Plain single-site U-Net references for the five post-first sites."""

from base import *


def criterion(z, y):
    p = z.softmax(1)
    target = torch.stack((1 - y, y), 1).float()
    return 1 - (2 * (p * target).sum() + 1) / (p.sum() + target.sum() + 1) + F.cross_entropy(z, y)


class TrainStep:
    """Capture a full four-slice forward/backward. Adam and partial batches stay eager."""

    def __init__(self, model, x, y):
        self.net = model
        self.x = x[:4].clone()
        self.y = y[:4].clone()
        self.graph = None
        before = buffers(model)
        self.graph_enabled = os.environ.get("TRAIN_GRAPHS", "1") == "1"
        if self.graph_enabled:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.compute()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.compute()
            self.graph.replay()
            assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
            check = torch.cat(
                [p.grad.flatten() for p in model.parameters() if p.requires_grad]
            ).clone()
            captured_loss = self.loss
            initial = captured_loss.detach().clone()
            self.compute()
            test = torch.cat([p.grad.flatten() for p in model.parameters() if p.requires_grad])
            assert torch.allclose(initial, self.loss, atol=1e-6, rtol=1e-5)
            assert (test - check).norm() <= test.norm() * 0.001 + 1e-6
            self.loss = captured_loss
        restore(model, before)

    def compute(self):
        self.net.zero_grad(set_to_none=False)
        self.loss = criterion(self.net(self.x), self.y)
        self.loss.backward()

    def __call__(self, x, y):
        if self.graph is None or len(x) != 4:
            self.net.zero_grad(set_to_none=False)
            loss = criterion(self.net(x), y)
            loss.backward()
            return loss.detach()
        self.x.copy_(x)
        self.y.copy_(y)
        self.graph.replay()
        return self.loss.detach()


@torch.no_grad()
def validate(runner, x, y):
    with torch.random.fork_rng(devices=[0]):
        pred = runner(x)
    total = pred.sum() + y.sum()
    assert total.item() > 0
    return 2 * int((pred * y).sum().item()) / int(total.item())


def run(site, s):
    dest = root / "private" / f"r_{site}_{s}.json"
    key = f"{site}_{s}"
    if dest.is_file():
        r = read(dest)
        assert r["site"] == site and r["seed"] == s and len(r["history"]) == 50
        return
    limit()
    before = time.time()
    verify_initial(s)
    model = make("plain", s).cuda().train()
    seed0(900000 + s)
    tr_x, tr_y, _ = load(site, "train")
    val_x, val_y, ends = load(site, "val")
    x = tr_x.cuda()
    y = tr_y.cuda().long()
    a = val_x[: ends[0]].cuda()
    b = val_y[: ends[0]].cuda()
    loader = DataLoader(
        torch.arange(len(x)), batch_size=4, shuffle=True, drop_last=False, num_workers=0
    )
    opt = torch.optim.Adam(model.parameters(), lr=2e-4)
    runner = Single(model)
    step = TrainStep(model, x, y)
    history = []
    best = -1.0
    epoch_best = None
    steps = 0
    initial = next(model.parameters()).detach().clone()
    for epoch in range(1, 51):
        model.train()
        losses = torch.zeros((), device="cuda")
        indices = []
        for ids in loader:
            indices.extend(ids.tolist())
            ids = ids.cuda(non_blocking=True)
            z = step(x[ids], y[ids])
            losses.add_(z)
            opt.step()
            steps += 1
        assert sorted(indices) == list(range(len(x)))
        loss = losses.item() / len(loader)
        assert math.isfinite(loss)
        score_val = validate(runner, a, b)
        history.append([loss, score_val])
        if score_val > best:
            epoch_best = epoch
            best = score_val
            chosen = {k: v.detach().clone() for k, v in model.state_dict().items()}
        for group in opt.param_groups:
            group["lr"] *= 0.99
        if epoch == 1 or epoch % 5 == 0:
            limit()
            log(
                site=site,
                seed=s,
                epoch=epoch,
                steps=steps,
                val=round(score_val, 5),
                selected=epoch_best,
                loss=round(loss, 5),
                duration=round(time.time() - before, 2),
            )
    assert steps == 50 * math.ceil(len(x) / 4) and all(
        int(k["step"]) == steps for k in opt.state.values()
    )
    assert not torch.equal(next(model.parameters()), initial)
    assert all(torch.isfinite(v).all() for v in chosen.values() if v.is_floating_point())
    assert epoch_best == 1 + int(np.argmax([q[1] for q in history]))
    model.load_state_dict(chosen, strict=True)
    assert abs(validate(runner, a, b) - best) < 1e-6
    # Lock the validation choice before accessing test data.
    path = root / "private" / f"w_{key}.pt"
    temp = path.with_suffix(".tmp")
    torch.save(dict(model=chosen, site=site, seed=s, epoch=epoch_best), temp)
    temp.replace(path)
    test_x, test_y, ends = load(site, "test")
    evaluated = counts(runner(test_x.cuda()), test_y.cuda(), ends)
    dice = score(evaluated)
    assert dice > 0
    put(
        dest,
        dict(
            site=site,
            seed=s,
            epoch=epoch_best,
            best=best,
            history=history,
            steps=steps,
            observations=evaluated,
            score=dice,
            duration=time.time() - before,
        ),
    )
    log(
        done=key,
        steps=steps,
        peak=round(torch.cuda.max_memory_reserved() / 2**20),
        elapsed=round(time.time() - before, 2),
    )


setup()
worklist = [(i, s) for s in seeds for i in (6, 5, 3, 2, 4)]
for site, seed in worklist[int(os.environ["LANE"]) :: int(os.environ["LANES"])]:
    run(site, seed)
    torch.cuda.empty_cache()
