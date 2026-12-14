"""Resume the same training schedule after two finished and verified replicas."""
import os
from pathlib import Path
import torch
import learn


def verify_finished():
    assert learn.SEEDS == (1, 2, 3, 4, 5)
    for seed in (1, 2):
        info=learn.read(f'state/trained_{seed}.json')
        path=Path('weights')/f'replica_{seed}.pt'
        snap=torch.load(path,weights_only=True,map_location='cpu')
        assert info['complete'] and snap['seed']==info['seed']==seed
        assert info['steps']==learn.STEPS*learn.EPOCHS==84450
        assert snap['epoch']==info['epochs']==len(info['losses'])==150
        assert snap['losses']==info['losses']
        net=learn.architecture(seed)
        learn.validate_sd(snap['weights'])
        net.load_state_dict(snap['weights'],strict=True)
        learn.check_counter(net,info['steps'])
    return [1,2]


def run():
    complete=verify_finished()
    assert torch.cuda.device_count()==1 and os.environ['CUDA_VISIBLE_DEVICES']==os.environ['DEVICE_UUID']
    before=learn.read('state/numerics.json')
    prior=Path('state/numerics_initial.json')
    if not prior.exists():
        learn.save(prior,before)
    assert learn.read(prior)['deterministic']
    learn.emit(event='resume_verified',completed=complete)
    # train() loads a finished replica and its range(151,151) is empty.
    # There are no optimizer steps or checkpoint writes for either of those seeds.
    learn.run()
    after=learn.read('state/numerics.json')
    learn.save('state/resume_verified.json',dict(complete=complete,unchanged_check=before==after))


if __name__=='__main__':
    run()
