"""Supplementary plots from existing real measurements (no fitting or GPU rerun)."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from equations import memory

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'; FIG=OUT/'figures'
df=pd.read_csv(OUT/'predictions.csv')
hw=json.loads((OUT/'hardware.json').read_text())
fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
ss=np.linspace(32,512,300)
cap=hw['total_memory_bytes']
capacity=(cap-memory(0,0))/(52*ss**2)
for status,g in df.groupby('status'):
    ax.scatter(g.S,g.B,label=f'Measured: {status}',s=23,marker='x' if status=='OOM' else 'o')
ax.plot(ss,capacity,'k--',label='Analytic capacity boundary (extrapolated)')
ax.axhspan(1,256,color='0.8',alpha=.18,label='Tested batch-size range')
ax.set(xscale='log',yscale='log',xlabel='Image side S [pixels]',ylabel='Batch size B [images]',ylim=(.8,capacity.max()*1.4),title='Measured feasibility versus ideal-memory capacity')
ax.legend(loc='upper right'); ax.grid(alpha=.22); fig.savefig(FIG/'oom_full_boundary.png',dpi=180); plt.close(fig)

v=df[(df.is_validation==1)&(df.status=='OK')].copy()
x=v.memory_bytes.to_numpy()/2**20
p=v.memory_pred.to_numpy()/2**20
q=p+16*v.B.to_numpy()*v.S.to_numpy()**2/2**20
fig,ax=plt.subplots(figsize=(7,5.5),layout='constrained')
ax.scatter(x,p,s=24,alpha=.75,label='Primary ideal-live-tensor formula')
ax.scatter(x,q,s=24,marker='^',alpha=.75,label='Sensitivity: include pooling indices')
lo=min(x.min(),p.min(),q.min()); hi=max(x.max(),p.max(),q.max())
ax.plot([lo,hi],[lo,hi],'k--',label='Perfect agreement')
ax.set(xscale='log',yscale='log',xlabel='Measured peak allocation [MiB]',ylabel='Predicted peak allocation [MiB]',title='Held-out memory: analytical sensitivity analysis')
ax.legend(); ax.grid(alpha=.2); fig.savefig(FIG/'memory_sensitivity.png',dpi=180); plt.close(fig)
