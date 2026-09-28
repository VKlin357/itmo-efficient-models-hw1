"""FP32 analytic model. All functions accept broadcastable NumPy inputs."""
import numpy as np

CONVS = [(7,3,32,1,2),(5,32,64,4,4),(3,64,128,4,8),(1,128,256,8,8),(3,256,256,8,16),(1,256,512,16,16)]
PARAMS = sum(k*k*ci*co for k,ci,co,_,_ in CONVS) + 512*256+256+256*100+100


def layer_costs(image_size, batch):
    """List of (name, FP arithmetic FLOPs, ideal logical bytes moved).
    MAC=2 FLOPs. Count avgpool sum/divide and linear bias adds separately.
    ReLU and maxpool comparisons are not FP arithmetic; include their traffic.
    Flatten is a view. Traffic assumes one read per input/weight and one write
    per output, not measured DRAM traffic. ReLU is in-place but reads/writes.
    """
    s,b=np.broadcast_arrays(np.asarray(image_size,dtype=float),np.asarray(batch,dtype=float))
    z=np.zeros_like(s); layers=[]
    for i,(k,ci,co,di,do) in enumerate(CONVS):
        x=b*ci*(s/di)**2; y=b*co*(s/do)**2; w=k*k*ci*co
        layers.extend([(f'conv{i+1}',2*w*b*(s/do)**2,4*(x+y+w)),(f'relu{i+1}',z,8*y)])
        if i==0:
            layers.append(('maxpool',z,4*(y+b*32*(s/4)**2)))
    a=b*512*(s/16)**2
    layers.extend([('avgpool',a,4*(a+b*512)),('fc1',b*(2*512*256+256),4*(b*(512+256)+512*256+256)),('relu7',z,8*b*256),('fc2',b*(2*256*100+100),4*(b*(256+100)+256*100+100))])
    return layers


def flops(image_size,batch):
    return sum(f for _,f,_ in layer_costs(image_size,batch))


def bytes_moved(image_size,batch):
    return sum(q for _,_,q in layer_costs(image_size,batch))


def memory(image_size,batch):
    # Original input remains referenced by caller. Peak live tensors at pool:
    # original 3BS² + conv1 8BS² + pool output 2BS². Weights always resident.
    # Excludes allocator rounding, cuDNN workspace and context allocations.
    s,b=np.broadcast_arrays(np.asarray(image_size,dtype=float),np.asarray(batch,dtype=float))
    return 4*(PARAMS+13*b*s*s)


def latency(image_size,batch,theta):
    """Seconds; per-op roofline with an effective launch floor."""
    t,r,w = (theta[k] for k in ('launch_s','flops_per_s','bytes_per_s'))
    return sum(np.maximum(t,np.maximum(f/r,q/w)) for _,f,q in layer_costs(image_size,batch))


def energy(image_size,batch,theta_energy):
    """Whole GPU joules: baseline power times latency + effective activity costs."""
    return (theta_energy['power_w']*latency(image_size,batch,theta_energy['latency_theta']) + theta_energy['joules_per_flop']*flops(image_size,batch) + theta_energy['joules_per_byte']*bytes_moved(image_size,batch))


def regime(image_size,batch,theta):
    t,r,w=(theta[k] for k in ('launch_s','flops_per_s','bytes_per_s'))
    terms=[np.stack(np.broadcast_arrays(t,f/r,q/w)) for _,f,q in layer_costs(image_size,batch)]
    totals=np.sum([np.where(a==a.max(axis=0),a,0) for a in terms],axis=0)
    return np.array(['launch','compute','memory'])[np.argmax(totals,axis=0)]
