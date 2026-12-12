from base import *
import traceback
passed=True
for idx in ([0,3,4] if os.environ['CUDA_VISIBLE_DEVICES']=='6' else [1,2,5]):
    m=methods[idx]
    try:
        p,ref=locations(m,1)
        for t in (0,3):
            net=build(m,p,t)
            z=features(net,m,data(1,'val'))
            fg,err,old=verify(net,m,t,ref[t][t])
            print(m,t,z.shape,old,err,flush=True)
            del net
    except Exception:
        traceback.print_exc()
        passed=False
sys.exit(0 if passed else 1)
