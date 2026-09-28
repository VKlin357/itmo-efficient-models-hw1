"""Fit only the base grid; report unseen-coordinate accuracy, never fit validation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import least_squares, nnls
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from equations import flops, memory, latency, energy, bytes_moved, regime, layer_costs
from measure import grid

ROOT=Path(__file__).resolve().parent; OUT=ROOT/'results'; FIG=OUT/'figures'

def fit_latency(s,b,y):
    keys=['launch_s','flops_per_s','bytes_per_s']
    def unpack(x): return dict(zip(keys,np.exp(x)))
    def res(x): return np.log(latency(s,b,unpack(x)))-np.log(y)
    fits=[]
    bounds=(np.log([1e-8,1e8,1e6]),np.log([1e-1,1e15,1e15]))
    for t in (2e-6,2e-5,2e-4):
        for r in (1e11,1e12,1e13):
            for w in (1e9,1e11,1e12):
                fits.append(least_squares(res,np.log([t,r,w]),bounds=bounds,max_nfev=500))
    best=min(fits,key=lambda f:np.sum(f.fun**2))
    return unpack(best.x),float(np.linalg.cond(best.jac))

def fit_energy(s,b,y,lt):
    x=np.column_stack([latency(s,b,lt),flops(s,b),bytes_moved(s,b)])
    # Scale columns; relative residuals so large cases do not dominate.
    scale=np.linalg.norm(x/y[:,None],axis=0); xs=(x/y[:,None])/scale
    coeff,_=nnls(xs,np.ones(len(y)))
    return dict(zip(['power_w','joules_per_flop','joules_per_byte'],(coeff/scale).tolist()),latency_theta=lt),float(np.linalg.cond(xs))

def metrics(y,p):
    a=np.asarray(y,dtype=float); b=np.asarray(p,dtype=float); keep=np.isfinite(a)&np.isfinite(b)&(a>0)
    a,b=a[keep],b[keep]
    if not len(a): return {'n':0}
    return {'n':len(a),'MAPE_pct':float(np.mean(np.abs(b/a-1))*100),'median_APE_pct':float(np.median(np.abs(b/a-1))*100),'RMSE':float(np.sqrt(np.mean((a-b)**2))),'bias_pct':float(np.mean(b/a-1)*100)}

def plot_curves(df,observed,predicted,scale,unit,title,filename):
    batches=sorted(df.B.unique()); fig,axes=plt.subplots(3,4,figsize=(17,11),sharex=True,sharey=True,layout='constrained')
    for ax,b in zip(axes.flat,batches):
        g=df[df.B==b].sort_values('S'); ax.plot(g.S,g[predicted]*scale,color='#1f77b4',lw=1.6,label='Analytical prediction')
        for v,c,m,label in [(0,'#1b7a46','o','Calibration measured'),(1,'#c24c14','^','Held-out measured')]:
            h=g[(g.is_validation==v)&g[observed].notna()&(g.status!='OOM')&(g.status!='ERROR')]; ax.scatter(h.S,h[observed]*scale,c=c,marker=m,s=23,label=label,zorder=3)
        ax.set_title(f'B = {b}'); ax.set_xscale('log',base=2); ax.set_yscale('log'); ax.grid(True,alpha=.22)
    for ax in list(axes.flat)[len(batches):]: ax.axis('off')
    fig.supxlabel('Image side S [pixels]'); fig.supylabel(unit); fig.suptitle(title,fontsize=15)
    handles,labels=axes.flat[0].get_legend_handles_labels(); fig.legend(handles,labels,loc='outside lower center',ncols=3)
    fig.savefig(FIG/filename,dpi=150); plt.close(fig)

def parity(df,obs,pred,unit,name):
    fig,ax=plt.subplots(figsize=(6,5),layout='constrained'); allv=[]
    for v,marker,label in [(0,'o','Calibration'),(1,'^','Held-out')]:
        g=df[(df.is_validation==v)&df[obs].notna()&~df.status.isin(['OOM','ERROR'])]; ax.scatter(g[obs],g[pred],marker=marker,label=label,alpha=.75); allv.extend(g[obs]); allv.extend(g[pred])
    if allv: lo,hi=min(allv),max(allv); ax.plot([lo,hi],[lo,hi],'k--',label='Perfect agreement')
    ax.set(xscale='log',yscale='log',xlabel=f'Measured [{unit}]',ylabel=f'Predicted [{unit}]',title=name); ax.legend(); ax.grid(alpha=.2); fig.savefig(FIG/f'{name.lower()}_parity.png',dpi=150); plt.close(fig)

def main():
    FIG.mkdir(parents=True,exist_ok=True); df=pd.read_csv(OUT/'measurements.csv'); hw=json.loads((OUT/'hardware.json').read_text())
    expected={(s,b,v) for s,b,v in grid()}; actual=set(map(tuple,df[['S','B','is_validation']].to_numpy()))
    if expected!=actual or len(df)!=132: raise SystemExit('Full grid of 132 unique configurations required; finish measure.py first.')
    good=~df.status.isin(['OOM','ERROR']); tr=df[(df.is_validation==0)&good]; trl=tr.dropna(subset=['latency_s']); tre=tr.dropna(subset=['energy_j'])
    if len(trl)<6 or len(tre)<6: raise SystemExit('Not enough real successful calibration measurements. Inspect errors and NVML.')
    lt,cl=fit_latency(trl.S.to_numpy(),trl.B.to_numpy(),trl.latency_s.to_numpy()); et,ce=fit_energy(tre.S.to_numpy(),tre.B.to_numpy(),tre.energy_j.to_numpy(),lt)
    theta={'latency':lt,'energy':et,'latency_jacobian_condition':cl if np.isfinite(cl) else None,'energy_design_condition':ce if np.isfinite(ce) else None,'split':'base 7x9 train; any additional coordinate held out'}; (OUT/'theta.json').write_text(json.dumps(theta,indent=2,allow_nan=False))
    s,b=df.S.to_numpy(),df.B.to_numpy(); df['flops_pred']=flops(s,b); df['memory_pred']=memory(s,b); df['latency_pred']=latency(s,b,lt); df['energy_pred']=energy(s,b,et); df['regime']=regime(s,b,lt); df['memory_predicts_oom']=df.memory_pred>hw['total_memory_bytes']; df.to_csv(OUT/'predictions.csv',index=False)
    summary={}; pairs=[('flops_observed','flops_pred',1e-9,'GFLOPs','FLOPs: shape-derived reference vs formula','flops.png'),('memory_bytes','memory_pred',2**-20,'MiB','Peak CUDA allocated memory','memory.png'),('latency_s','latency_pred',1e3,'ms','Synchronized wall-clock latency','latency.png'),('energy_j','energy_pred',1,'J','Whole-GPU energy per forward','energy.png')]
    for obs,pred,scale,unit,title,filename in pairs:
        plot_curves(df,obs,pred,scale,unit,title,filename)
        summary[obs]={str(v):metrics(df.loc[good&(df.is_validation==v),obs],df.loc[good&(df.is_validation==v),pred]) for v in (0,1)}
        if obs in ('latency_s','energy_j','memory_bytes'): parity(df,obs,pred,{'latency_s':'s','energy_j':'J','memory_bytes':'bytes'}[obs],obs.split('_')[0].title())
    # Residuals by predicted regime, using validation points only.
    val=df[good&(df.is_validation==1)].copy(); byreg={r:metrics(g.latency_s,g.latency_pred) for r,g in val.groupby('regime')}; summary['heldout_latency_by_regime']=byreg
    fig,ax=plt.subplots(figsize=(8,5),layout='constrained');
    for r,g in val.dropna(subset=['latency_s']).groupby('regime'): ax.scatter(g.flops_pred,g.latency_pred/g.latency_s-1,label=r,alpha=.8)
    ax.axhline(0,color='k',ls='--'); ax.set(xscale='log',xlabel='Analytic FLOPs',ylabel='Relative latency residual (pred/meas - 1)',title='Held-out residuals by dominant model regime'); ax.legend(); ax.grid(alpha=.2); fig.savefig(FIG/'regimes.png',dpi=150); plt.close(fig)
    oom=df.status=='OOM'; pred=df.memory_predicts_oom; summary['oom']={'observed':int(oom.sum()),'predicted_lower_bound_exceeds_capacity':int(pred.sum()),'both':int((oom&pred).sum()),'observed_only':int((oom&~pred).sum()),'predicted_only':int((~oom&pred).sum())}; summary['status_counts']=df.status.value_counts().to_dict(); (OUT/'metrics.json').write_text(json.dumps(summary,indent=2))
    fig,ax=plt.subplots(figsize=(8,5),layout='constrained');
    for status,g in df.groupby('status'): ax.scatter(g.S,g.B,label=status,s=40,marker='x' if status=='OOM' else 'o')
    ss=np.linspace(32,512,300); ax.plot(ss,(hw['total_memory_bytes']/4-memory(0,0)/4)/(13*ss**2),'k--',label='Analytic capacity boundary'); ax.set(xscale='log',yscale='log',xlabel='S [pixels]',ylabel='B [images]',ylim=(.8,350),title='Measured feasibility and analytic memory boundary'); ax.legend(); fig.savefig(FIG/'oom.png',dpi=150); plt.close(fig)
    lines=['# Experimental results','',f"GPU: {hw['gpu']}; PyTorch {hw['torch']}; CUDA {hw['cuda']}; cuDNN {hw['cudnn']}; driver {hw['driver']}. FP32, TF32 disabled.",'',f"Grid: 132, statuses: {summary['status_counts']}. Training: 63 base points before exclusions; validation: 69 additional-coordinate points before exclusions.",'','| Quantity | Train MAPE | Held-out MAPE | Held-out n |','|---|---:|---:|---:|']
    for obs,*_ in pairs:
        a=summary[obs]['0']; z=summary[obs]['1']; lines.append(f"| {obs} | {a.get('MAPE_pct',float('nan')):.2f}% | {z.get('MAPE_pct',float('nan')):.2f}% | {z['n']} |")
    lines+=['','## Discussion',f"The fitted roofline assigns validation points to the following dominant regimes: {byreg}. These assignments are model-based, not hardware-counter measurements. If a regime is absent, the grid did not establish it; no transition is claimed without evidence.",f"Observed OOM comparison: {summary['oom']}. Analytical live memory excludes cuDNN workspace and allocation rounding, so it is a lower bound, not a promise of fitting. GPU capacity is not identical to available allocation capacity.",f"Latency Jacobian condition: {cl:.3g}; energy design condition: {ce:.3g}. Large values imply weakly identifiable physical coefficients. Treat them as effective fitting parameters rather than measured hardware specifications.","The per-layer roofline ignores layout transformations, kernel choice changes, caching, occupancy, and overlap. Abrupt residual changes can be caused by cuDNN heuristics, but profiling is needed to establish causality. Whole-GPU energy includes idle/background power; NVML temporal resolution and repeated-forward batching can bias small cases. Energy model uses the fitted latency, not measured validation latency.","FLOPs reference uses actual tensor shapes and module metadata, not GPU instruction counters. The model predicts semantic arithmetic; actual kernels can perform different numbers of operations.",'','See `figures/` and `metrics.json` for measured/predicted curves, parity, residuals, OOM, and regime breakdown.']
    (OUT/'REPORT.md').write_text('\n\n'.join(lines[:7])+'\n'+'\n'.join(lines[7:])+'\n'); print('\n'.join(lines))
if __name__=='__main__': main()
