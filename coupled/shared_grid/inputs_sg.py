"""Read only the frozen arrivals, predictions, terms and electricity time series."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
from src.grid import C,Radial
from src.workload import scenario as legacy,spread
from dispatch import Dispatch
ROOT=Path('shared_grid')
R=ROOT/'results'
CFG=json.loads((ROOT/'config.json').read_text())
def grid(cfg=CFG):
    g=Radial()
    g.b=np.array(cfg['buses'])-1
    n=cfg['N']
    assert n>=2 and len(set(g.b))==len(g.b)==n and np.all((g.b>=1)&(g.b<33))
    g.H=g.D[:,g.b]
    g.U=g.B[:,g.b]
    return g

def data(ds,seed,hold=False,cfg=CFG):
    # The old reader draws the B75 contracts and eligibility in a fixed order.
    # Rebuild the time-by-center history for arbitrary N, before any window split.
    s=legacy(ds,seed,'B',cfg['target'])
    n=cfg['N']
    assert all(len(cfg[k])==n for k in ('ownership','capacity_weights','pue','buses'))
    probs=np.array(cfg['ownership'])
    weights=np.array(cfg['capacity_weights'])
    assert np.all(probs>=0) and np.all(weights>0) and np.isclose(sum(probs),1) and np.isclose(sum(weights),1)
    rng=np.random.default_rng(seed+C['owner_seed_offset'])
    s.owner=np.searchsorted(np.cumsum(100*probs),100*rng.random(s.n))
    c=weights*s.cap.sum()
    s.cap=c.astype(int)
    s.cap[np.argsort(s.cap-c)[:round(c.sum())-s.cap.sum()]]+=1
    assert min(s.cap)>0 and max(s.owner)<n
    s.cpu=np.maximum(s.cap*C['cpu_per_gpu'],C['cpu_node_floor'])
    pue=np.array(cfg['pue'])
    s.idle=s.cap*(C[ds]['idle_gpu_kW']+C['it_per_card_kW'])*pue/1000
    s.beta=(C[ds]['tdp_kW']*s.active-C[ds]['idle_gpu_kW'])*pue/1000
    s.kappa=C['admm']['queue_value']*s.cap.sum()/(s.beta@s.cap)**2
    s.offset=24*cfg['calibration_days'][ds] if hold else 0
    i0=s.arr.searchsorted(s.offset)
    for k in ['id','arr','owner','mobile','data','due','deadline','cpu_req','pred','runtime','revenue','fine0','fine1','dead']:
        setattr(s,k,getattr(s,k)[i0:].copy())
    for k in ['arr','due','deadline']:
        setattr(s,k,getattr(s,k)-s.offset)
    for k in ['rrp','demand','forecast_price','forecast_base']:
        setattr(s,k,getattr(s,k)[s.offset:].copy())
    s.n-=i0
    s.T-=s.offset
    s.prior=np.zeros((s.T,n,3))
    # Lagged historical input only. Cold start in holdout uses no prefix job history.
    stream=np.zeros_like(s.prior)
    for ch,y in enumerate([s.pred,s.pred*s.mobile,s.pred*(s.due>=s.arr+s.pred+1)]):
        np.add.at(stream[:,:,ch],(s.arr.astype(int),s.owner),y)
    for u in range(24,s.T,24):
        s.prior[u:u+24]=stream[max(0,u-C['history_days']*24):u].reshape(-1,24,n,3).mean(0)
    assert s.cpu_req.max()<=s.cpu.min()
    return s

def locked(e,t):
    # Immutable running load, estimated without observing remaining duration.
    s=e.s
    ret=np.tile(s.idle,(24,1))
    for i,q in enumerate(e.running):
        ids=[j for _,j in q]
        if ids:
            remaining=np.maximum(C["forecast_residual_floor_h"],s.pred[ids]-(t-e.start[ids]))
            ret[:,i]+=s.beta[i]*spread(np.zeros(len(ids)),remaining,24)
    return ret

def calibrate():
    R.mkdir(parents=True,exist_ok=True)
    rows=[]
    for ds in CFG['datasets']:
        h=24*CFG['calibration_days'][ds]
        trace=[]
        for seed in CFG['seeds']:
            s=data(ds,seed)
            n=len(s.cap)
            e=Dispatch(s)
            for u in range(0,h,24):
                e.allocate(u,dict(w=np.zeros((24,n,n)),p=np.zeros((24,n,n)),delay=np.zeros((24,n)),
                                  confirmed=np.tile(s.idle,(24,1))))
            assert e.next_job==s.arr.searchsorted(h)
            trace.extend(e.diagnostics['event_mwh'][:h])
        a=np.array(trace)
        pd.DataFrame(a.reshape(-1,h).T,columns=CFG['seeds']).to_csv(R/(ds+'_reference.csv'),index_label='hour')
        for tier,q in CFG['capacity_quantiles'].items():
            f=float(np.quantile(a,q))
            assert f>s.idle.sum()+max(s.beta)
            rows.append(dict(dataset=ds,tier=tier,quantile=q,F_MW=f,expected_pct=100*np.mean(a>f+1e-9),
                             idle_MW=s.idle.sum(),full_MW=s.idle.sum()+s.cap@s.beta,kappa=s.kappa,
                             prefix_h=h,prefix_jobs=e.next_job,test_jobs=s.n-e.next_job))
    df=pd.DataFrame(rows)
    path=R/'calibration.csv'
    payload=df.to_csv(index=False).encode()
    if path.exists() and path.read_bytes()!=payload:
        raise ValueError('Existing calibration lock differs. Select a new output directory for changed configuration.')
    path.write_bytes(payload)
    (R/'calibration.sha256').write_text(hashlib.sha256(payload).hexdigest()+'  calibration.csv\n')
    print(df.to_string(index=False))
def capacity(ds,tier):
    if tier=='original':return np.inf
    raw=(R/'calibration.csv').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==(R/'calibration.sha256').read_text().split()[0]
    return pd.read_csv(R/'calibration.csv',float_precision='round_trip').set_index(['dataset','tier']).loc[(ds,tier),'F_MW']
if __name__=='__main__':calibrate()
