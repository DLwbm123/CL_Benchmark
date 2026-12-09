"""Apply boxes at test time to the original unprompted checkpoints."""

import json
import os
from pathlib import Path

import torch

import worker as core

root = Path.cwd()
config = json.loads(os.environ["BUNDLE_CONFIG"])
assert config["test"] and "checkpoint_source" in config
source = root / config["checkpoint_source"]
output = root / config["output"]
output.mkdir(parents=True, exist_ok=True)
for stage in range(1, config["stages"] + 1):
    name = f"s{stage:02}.pt"
    checkpoint = source / name
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    (output / name).symlink_to(checkpoint.absolute())
torch.set_num_threads(2)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
core.test(config, output)
