"""Run supplementary and whole-heart readouts serially, within the original guard."""
import torch
import supplement, native
import gc
supplement.run_all()
gc.collect()
torch.cuda.empty_cache()
native.main()
