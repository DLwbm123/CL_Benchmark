"""Common I/O for a single protected run. Writes stay under the working directory."""
import json, os, time
from pathlib import Path
import torch
W = Path.cwd()
STATE = W / 'state'
SEEDS = (1, 2, 3, 4, 5)

def read(p):
    return json.loads(Path(p).read_text())

def write(p, data):
    p = Path(p)
    assert W in p.resolve().parents
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix('.writing')
    tmp.write_text(json.dumps(data, allow_nan=False, ensure_ascii=False)+'\n')
    tmp.replace(p)

def emit(**data):
    data['time'] = time.time()
    print(json.dumps(data, allow_nan=False), flush=True)
    write(STATE/('progress_'+os.environ['BLOCK']+'.json'), data)

def load(p):
    return torch.load(p, weights_only=True, map_location='cpu')

def init():
    assert torch.cuda.device_count()==1
    assert os.environ['CUDA_VISIBLE_DEVICES']==os.environ['DEVICE_UUID']
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.35)
    emit(event='init', runtime=torch.__version__, gpu=torch.cuda.get_device_name(0))
