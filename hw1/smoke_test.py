import numpy as np
import torch
from models import make_model
from equations import *
from measure import grid,shape_flops
m=make_model(); assert sum(p.numel() for p in m.parameters())==PARAMS==1040324
with torch.inference_mode():
    for s,b in [(32,1),(64,2),(80,1)]:
        x=torch.randn(b,3,s,s); assert m(x).shape==(b,100); assert shape_flops(m,x)==flops(s,b)
s=np.array([32,80])[:,None]; b=np.array([1,2,29]); assert flops(s,b).shape==(2,3)
np.testing.assert_equal(flops(s,b),17714*b*s*s+313700*b)
np.testing.assert_equal(bytes_moved(s,b),364*b*s*s+8592*b+4161296)
np.testing.assert_equal(memory(s,b),4161296+52*b*s*s)
t={'launch_s':1e-5,'flops_per_s':1e12,'bytes_per_s':1e11}; e={'power_w':30,'joules_per_flop':1e-12,'joules_per_byte':1e-10,'latency_theta':t}
assert np.all(latency(s,b,t)>0) and np.all(energy(s,b,e)>0)
assert len(grid())==132 and sum(v for s,b,v in grid())==69 and len(set(grid()))==132
print('CPU smoke tests passed. No GPU measurements performed.')
