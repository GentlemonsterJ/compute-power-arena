"""Reconcile stored meters, contracts and immutable run outputs. No policy calls."""
import json
from pathlib import Path
import hashlib,sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from simulate import ROOT,DESIGN,save,occupation
OUT=ROOT/'checks'
OUT.mkdir(exist_ok=True)

def inspect(path):
    meta=json.loads(path.read_text())
    p=path.parent
    j=pd.read_parquet(p/'jobs.parquet')
    w=meta['warm'];h=meta['hours'];end=w+h+72
    with np.load(p/'grid.npz') as grid:
        dt=float(grid['dt']); n=round(1/dt)
        assert abs(dt*n-1)<1e-8
        cap=np.array([36,29,25,17] if meta['dataset']=='kestrel' else [8,7,6,4])
        assert sum(cap)==meta['total_gpu']
        active=grid['busy'][:h*n]
        assert np.all(active<=cap+1e-7) and np.all(active>=-1e-7)
        used=float(active.sum()*dt)
        starts=j.start.fillna(w+h).to_numpy()
        finish=starts+(j.worked_h/j.gpu).to_numpy()
        work=float(np.maximum(0,np.minimum(w+h,finish)-np.maximum(w,starts))@j.gpu.to_numpy(float))
        assert abs(work-used)<1e-5,(p,work,used)
        util=100*used/(h*cap.sum())
        assert 0<=util<=100+1e-8
        assert np.isclose(grid['mw'][:(end-w)*n].sum()*dt,meta['energy'])
        assert np.allclose(grid['gen'].sum(1),grid['load'].sum(1),rtol=0,atol=1e-6)
        assert np.all(np.abs(grid['flow'])<=grid['limits']+1e-6)
        if meta['feedback_mode']=='feeder_fixed':
            assert np.allclose(grid['price'],grid['base_series'][:,1:],rtol=0,atol=1e-8)
    prior=meta['active_utilization']
    if not np.isclose(prior,util,rtol=0,atol=1e-8):
        # Obsolete preliminary display omitted dt; only accept the exact known dimensional error.
        assert n>1 and np.isclose(prior,util*n,atol=1e-8,rtol=0)
        backup=OUT/'before_dt'/path.relative_to(ROOT)
        backup.parent.mkdir(exist_ok=True,parents=True)
        if not backup.exists():backup.write_bytes(path.read_bytes())
        meta['active_utilization']=util
        save(p/'corrected.tmp',meta)
        (p/'corrected.tmp').replace(path)
    if meta['arm'][:3] in ('v20','v21') and 'trade_lost_delay_cost' not in meta:
        assert meta['late_quotes']==0
        meta['trade_lost_delay_cost']=0
        save(p/'complete.tmp',meta);(p/'complete.tmp').replace(path)
    z=j[j.arrival>=w]
    assert z.job_id.is_unique and z.settled.notna().all() and (z.settled<=end+1e-8).all()
    f=pd.read_parquet(p/'moves.parquet')
    ghost=0
    if len(f):
        q=f[f.reason.eq('release')].merge(j[['job_id','stopped','actual','start']],left_on='event',right_on='job_id')
        ghost=int((q.stopped.notna() & (q.time>q.stopped+1e-8)&np.isclose(q.time,q.start+q.actual)).sum())
        assert not ghost
    return dict(arm=meta['arm'],dataset=meta['dataset'],offset=meta['offset'],seed=meta['seed'],
                event_gpuh=work,meter_gpuh=used,utilization=util,queued_after_stop=ghost)
if __name__=='__main__':
    targets=sorted((ROOT/'runs').glob('*/*/*/metrics.json'))
    if '--partial' not in sys.argv:assert len(targets)==20*len(DESIGN['arms'])
    with ThreadPoolExecutor(5) as pool:
        vals=list(pool.map(inspect,targets))
        list(pool.map(inspect,sorted((ROOT/'smoke').glob('*/*/*/metrics.json'))))
    df=pd.DataFrame(vals)
    df.to_csv(OUT/'physical.csv',index=False)
    for stage in range(7):
        p=ROOT/'logs'/f'stage{stage}.csv'
        if not p.exists():continue
        old=pd.read_csv(p)
        fields=['arm','dataset','offset','seed']
        clean=old.merge(df[fields+['utilization']],on=fields,validate='1:1')
        if len(old)!=len(clean):continue
        if not np.allclose(clean.active_utilization,clean.utilization):
            if not (OUT/('initial_'+p.name)).exists():(OUT/('initial_'+p.name)).write_bytes(p.read_bytes())
            clean['active_utilization']=clean.pop('utilization')
            clean.to_csv(p,index=False)
        q=ROOT/'logs'/f'stage{stage}_means.csv'
        cols=pd.read_csv(q).columns.tolist()[2:]
        clean.groupby(fields[:2])[cols].mean().round(3).to_csv(q)
    print(len(vals),'verified; max abs GPUh difference',np.abs(df.event_gpuh-df.meter_gpuh).max())
