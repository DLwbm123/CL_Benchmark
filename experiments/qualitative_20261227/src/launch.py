"""Reproduce a frozen inference run in a fresh private workspace with three authorized devices."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

def main():
    os.umask(0o077)
    root = Path.cwd()
    assert root == Path(__file__).resolve().parents[1]
    assert (root / "src" / "control.py").is_file()
    assert Path(os.environ['ROOT_PATH']).is_absolute()
    devices = list(map(int, os.environ["DEVICE_INDICES"].split(",")))
    assert len(devices) == len(set(devices)) == 3
    assert shutil.disk_usage(root).free > 10_000_000_000
    dirs = ("logs", "state", "tmp", "private", "plots", "cache", "reports")
    if any((root / name).exists() for name in dirs):
        raise RuntimeError('Use a fresh private workspace, without an earlier run.')
    for name in dirs:
        (root / name).mkdir(mode=0o700)
    probe = root / 'tmp' / 'probe'
    probe.write_bytes(b'ok')
    assert probe.read_bytes() == b'ok'
    probe.unlink()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', CUDA_DEVICE_ORDER='PCI_BUS_ID',
               PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', HF_HUB_OFFLINE='1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               TORCH_COMPILE_DISABLE='1', TMPDIR=str(root/'tmp'),
               XDG_CACHE_HOME=str(root/'cache'), CUDA_CACHE_PATH=str(root/'cache/cu'),
               TORCH_HOME=str(root/'cache/th'), MPLCONFIGDIR=str(root/'cache/mpl'),
               TRITON_CACHE_DIR=str(root/'cache/tr'), HF_HOME=str(root/'cache/hf'))
    subprocess.run([sys.executable, '-B', 'src/protocol.py'], env=env, check=True)
    data = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.free',
                                    '--format=csv,noheader,nounits'], text=True)
    cards = {}
    for row in data.splitlines():
        index, uuid, free = row.split(', ')
        cards[int(index)] = (uuid, int(free))
    assert min(cards[i][1] for i in devices) > 14000
    plan = json.loads(Path('state/plan.json').read_text())
    setup = [(name, i, cards[i][0]) for name, i in zip(('O','C','DF'), devices)]
    start = time.time()
    bound = plan['budget']['wall_seconds']
    active = dict(attempt=1, start=start, deadline=start+bound, cards=setup)
    Path('state/active.json').write_text(json.dumps(active))
    with open('src/control.py','rb') as src, open('logs/control.log','wb') as log:
        subprocess.run(['timeout','-k','10s',str(bound-1)+'s','python','-B','-u','-'],
                       env=env, stdin=src, stdout=log, stderr=subprocess.STDOUT, check=True)
    if any(json.loads(Path('state/exit_1.json').read_text())['rc'].values()):
        raise RuntimeError('A worker did not complete. Inspect private logs.')
    for tool in ('audit', 'sample', 'planes'):
        subprocess.run([sys.executable, '-B', 'src/'+tool+'.py'], env=env, check=True)

if __name__ == '__main__':
    main()
