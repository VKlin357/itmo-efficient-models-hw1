"""Real CUDA benchmark. No synthetic measurements. Run on a single NVIDIA GPU."""
import argparse, csv, json, os, platform, threading, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from models import make_model
from equations import flops, memory, PARAMS

ROOT=Path(__file__).resolve().parent
BASE_S=[32,64,128,224,256,384,512]; BASE_B=[1,2,4,8,16,32,64,128,256]
FIELDS=['S','B','status','is_validation','flops_observed','latency_s','memory_bytes','energy_j','energy_method','energy_repeats','error']

def grid():
    rng=np.random.default_rng(42)
    extra_s=sorted(rng.choice([s for s in range(32,513,16) if s not in BASE_S],4,replace=False).tolist())
    extra_b=sorted(rng.choice([b for b in range(1,257) if b not in BASE_B],3,replace=False).tolist())
    # All cross-product points involving an extra coordinate are held out.
    return [(s,b,int(s not in BASE_S or b not in BASE_B)) for s in sorted(BASE_S+extra_s) for b in sorted(BASE_B+extra_b)]

def shape_flops(model,x):
    counts=[]; hooks=[]
    def hook(m,args,y):
        if isinstance(m,nn.Conv2d): counts.append(2*y.numel()*m.in_channels//m.groups*m.kernel_size[0]*m.kernel_size[1])
        elif isinstance(m,nn.Linear): counts.append(y.numel()*(2*m.in_features+int(m.bias is not None)))
        elif isinstance(m,nn.AdaptiveAvgPool2d): counts.append(args[0].numel())
    for m in model: hooks.append(m.register_forward_hook(hook))
    try: model(x)
    finally:
        for h in hooks: h.remove()
    return sum(counts)

class EnergyMeter:
    def __init__(self):
        import pynvml as nv
        self.nv=nv; nv.nvmlInit()
        # CUDA_VISIBLE_DEVICES can remap device 0: use UUID if available.
        props=torch.cuda.get_device_properties(0)
        uuid=getattr(props,'uuid',None)
        if uuid:
            try: self.h=nv.nvmlDeviceGetHandleByUUID(str(uuid))
            except Exception: self.h=None
        else: self.h=None
        if self.h is None:
            visible=os.getenv('CUDA_VISIBLE_DEVICES','0').split(',')[0]
            self.h=nv.nvmlDeviceGetHandleByIndex(int(visible)) if visible.isdigit() else nv.nvmlDeviceGetHandleByUUID(visible)
        try: nv.nvmlDeviceGetTotalEnergyConsumption(self.h); self.counter=True
        except nv.NVMLError: self.counter=False
    def watts(self): return self.nv.nvmlDeviceGetPowerUsage(self.h)/1000
    def measure(self,model,x,seconds):
        # Warm GPU into steady state; sustained block reduces coarse NVML resolution.
        start=time.perf_counter(); n=0
        while time.perf_counter()-start < 0.3:
            model(x); torch.cuda.synchronize(); n+=1
        samples=[]; stop=threading.Event(); errors=[]
        def poll():
            try:
                while not stop.is_set():
                    samples.append((time.perf_counter(),self.watts())); stop.wait(.025)
            except Exception as e: errors.append(e)
        thread=None
        if not self.counter:
            thread=threading.Thread(target=poll,daemon=True); thread.start()
        torch.cuda.synchronize()
        if self.counter: e0=self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h)
        t0=time.perf_counter(); n=0
        try:
            # Keep blocks small to limit enqueue backlog; synchronize at each block.
            while time.perf_counter()-t0 < seconds:
                for _ in range(4): model(x); n+=1
                torch.cuda.synchronize()
            t1=time.perf_counter()
            if self.counter: e1=self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h)
        finally:
            if thread: stop.set(); thread.join()
        if self.counter: joules=(e1-e0)/1000; method='nvml_total_energy'
        else:
            if errors: raise errors[0]
            if len(samples)<2: raise RuntimeError('Insufficient power samples')
            a=np.asarray(samples); ts=np.r_[t0,a[(a[:,0]>t0)&(a[:,0]<t1),0],t1]
            p=np.interp(ts,a[:,0],a[:,1]); joules=float(np.sum((p[1:]+p[:-1])*np.diff(ts)/2)); method='nvml_power_integral'
        if joules<=0: raise RuntimeError('Nonpositive energy reading')
        return joules/n,method,n

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--energy-seconds',type=float,default=3); ap.add_argument('--repeats',type=int,default=15); ap.add_argument('--warmup',type=int,default=5); ap.add_argument('--resume',action='store_true'); ap.add_argument('--limit',type=int,default=None,help='smoke only; omit for full grid'); args=ap.parse_args()
    if not torch.cuda.is_available(): raise SystemExit('CUDA GPU required; CPU cannot supply the requested data.')
    torch.manual_seed(42); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.allow_tf32=False; torch.backends.cuda.matmul.allow_tf32=False
    model=make_model().cuda().eval(); assert sum(p.numel() for p in model.parameters())==PARAMS
    out=ROOT/'results'; out.mkdir(exist_ok=True); path=out/'measurements.csv'; meta=out/'hardware.json'
    props=torch.cuda.get_device_properties(0)
    hardware={'gpu':props.name,'gpu_uuid':str(getattr(props,'uuid','unknown')),'total_memory_bytes':props.total_memory,'torch':torch.__version__,'cuda':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),'python':platform.python_version(),'platform':platform.platform(),'precision':'FP32','tf32':False,'cudnn_benchmark':False,'seed':42,'repeats':args.repeats,'warmup':args.warmup,'energy_seconds':args.energy_seconds}
    meter=EnergyMeter(); driver=meter.nv.nvmlSystemGetDriverVersion(); hardware['driver']=driver.decode() if isinstance(driver,bytes) else driver
    done=set()
    if args.resume and path.exists():
        if json.loads(meta.read_text())!=hardware: raise SystemExit('Resume hardware/protocol mismatch; use the same GPU and arguments or start fresh.')
        with path.open() as f: done={(int(r['S']),int(r['B'])) for r in csv.DictReader(f)}
    else: meta.write_text(json.dumps(hardware,indent=2)); path.unlink(missing_ok=True)
    with path.open('a',newline='') as f, torch.inference_mode():
        wr=csv.DictWriter(f,fieldnames=FIELDS)
        if not done: wr.writeheader(); f.flush()
        for s,b,val in grid()[:args.limit]:
            if (s,b) in done: continue
            row={'S':s,'B':b,'is_validation':val,'status':'OK'}; x=None
            try:
                torch.cuda.empty_cache(); x=torch.randn(b,3,s,s,device='cuda',dtype=torch.float32)
                for _ in range(args.warmup): model(x)
                torch.cuda.synchronize(); row['flops_observed']=shape_flops(model,x)
                assert row['flops_observed']==flops(s,b)
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); model(x); torch.cuda.synchronize()
                row['memory_bytes']=torch.cuda.max_memory_allocated()
                times=[]
                for _ in range(args.repeats):
                    torch.cuda.synchronize(); t=time.perf_counter(); model(x); torch.cuda.synchronize(); times.append(time.perf_counter()-t)
                row['latency_s']=float(np.median(times))
                try: row['energy_j'],row['energy_method'],row['energy_repeats']=meter.measure(model,x,args.energy_seconds)
                except torch.cuda.OutOfMemoryError: raise
                except Exception as e: row['status']='ENERGY_ERROR'; row['error']=repr(e)
            except torch.cuda.OutOfMemoryError as e: row.update(status='OOM',error=str(e).splitlines()[0])
            except Exception as e: row.update(status='ERROR',error=repr(e))
            finally: del x; torch.cuda.empty_cache()
            wr.writerow(row); f.flush(); print(f'{s=:4} {b=:3} {row["status"]} latency={row.get("latency_s","-")} energy={row.get("energy_j","-")}',flush=True)
    meter.nv.nvmlShutdown()
if __name__=='__main__': main()
