"""Five-seed continuation from the unchanged first site, one model on the card at a time."""
from study import *
def main():
    init()
    torch.cuda.set_per_process_memory_fraction(.18)
    lock=read('state/locked.json')
    assert lock['finalized'] and lock['seeds']==[1,2,3,4,5]
    for seed in lock['seeds']:
        for key,cfg in lock['selected'].items():
            gc.collect();torch.cuda.empty_cache()
            run_sequence(key,seed,cfg)
            log(trained=key,seed=seed)
    save_complete('finalfit',sequences=5*len(lock['selected']))
if __name__=='__main__':main()
