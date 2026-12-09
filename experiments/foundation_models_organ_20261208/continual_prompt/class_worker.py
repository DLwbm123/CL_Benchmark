"""Class-CL with one frozen, stage-one-derived ROI mask prompt for all classes."""

import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F

import class_core as core
from segment_anything.modeling import PromptEncoder

root = Path.cwd()
config = json.loads(os.environ["BUNDLE_CONFIG"])
assert config["method"] == "C2"
base_model = core.Model


class PromptedClassModel(base_model):
    def __init__(self, method, rank, alpha):
        super().__init__(method, rank, alpha)
        # Preserve the original class model's parameter initialization and RNG.
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            prompt = PromptEncoder(embed_dim=256, image_embedding_size=(16, 16),
                                   input_image_size=(256, 256), mask_in_chans=16).eval()
            path = root / "weights" / "b.pth"
            weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            prefix = "prompt_encoder."
            prompt.load_state_dict({k.removeprefix(prefix): v for k, v in weights.items()
                                    if k.startswith(prefix)}, strict=True)
            x0, y0, x1, y1 = config["roi"]
            assert 0 <= x0 < x1 <= core.SIZE and 0 <= y0 < y1 <= core.SIZE
            axis = (torch.arange(64) + 0.5) * 4
            mask = (axis[:, None] >= y0) & (axis[:, None] < y1)
            mask = mask & (axis[None, :] >= x0) & (axis[None, :] < x1)
            mask = mask[None, None].float().mul_(8).sub_(4)
            _, dense = prompt(points=None, boxes=None, masks=mask)
            _, empty = prompt(points=None, boxes=None, masks=None)
            offset = dense - empty
            assert offset.shape == (1, 256, 16, 16)
            assert torch.isfinite(offset).all() and offset.abs().max() > 0
        self.register_buffer("roi_offset", offset, persistent=False)

    def forward(self, images):
        x = images.unsqueeze(1)
        lo, hi = x.amin((2, 3), keepdim=True), x.amax((2, 3), keepdim=True)
        x = ((x - lo) / (hi - lo).clamp_min(1e-6)).expand(-1, 3, -1, -1)
        embeddings = self.encoder(x)
        embeddings = embeddings + self.roi_offset.to(dtype=embeddings.dtype)
        return F.interpolate(self.head(embeddings), (core.SIZE, core.SIZE),
                             mode="bilinear", align_corners=False)


def qualify(output):
    training = json.loads((output / "summary.json").read_text())
    assert [row["steps"] for row in training["stages"]] == [12, 12, 12]
    model = PromptedClassModel("C2", config["rank"], config["alpha"]).cuda().eval()
    records = []
    for task in range(3):
        ckpt = torch.load(output / f"s{task + 1:02}.pt", weights_only=True, map_location="cpu")
        core.restore(model, ckpt["delta"])
        validation = core.Data("class", task, "val")
        _, seen, classes = core.visible_classes("class", task)
        metrics = core.evaluate(model, validation, seen, classes, config["eval_batch"])
        assert math.isfinite(metrics["score"])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            prompted = model(validation.x[:2])
            no_prompt = base_model.forward(model, validation.x[:2])
        change = float((prompted - no_prompt).abs().max().item())
        assert math.isfinite(change) and change > 0
        records.append({"score": metrics["score"], "max_logit_delta": change})
    (output / "qualification.json").write_text(json.dumps(records, indent=2))
    print("Shared ROI prompt validated on the three class stages.", flush=True)


torch.set_num_threads(2)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
core.Model = PromptedClassModel
output = root / config["output"]
output.mkdir(parents=True, exist_ok=True)
if config.get("test"):
    core.test(config, output)
else:
    core.train(config, output)
    if config.get("preflight"):
        qualify(output)
