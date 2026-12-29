import json,copy
from pathlib import Path
from functools import lru_cache
import pandas as pd,numpy as np
from dataclasses import replace,dataclass
from stream import load,Job,MODEL,INPUT
from planning import RULES
ROOT=Path(__file__).resolve().parent
PROTO=json.loads((ROOT/'protocol.json').read_text())
@lru_cache(None)
def market():
    return pd.read_csv(INPUT/'aemo.csv')
def scenario(cfg,ds,offset,seed):
    w=PROTO["warm"] if cfg.get("warm","state")=="state" else 0
    h=cfg.get('duration',PROTO['test']); tail=cfg.get("tail",PROTO['tail'])
    start=offset-w
    s=load(ds,seed,h+w,start,tail,overrides=cfg.get("overrides"))
    if w and "migration_fraction" in cfg.get("overrides",{}):
        ref=load(ds,seed,h+w,start,tail)
        s.jobs=tuple(replace(j,mobile=r.mobile) if j.arrival<w else j for j,r in zip(s.jobs,ref.jobs,strict=True))
    s.w=w;s.end=w+h+tail;s.offset=start;s.cfg=cfg
    s.hist=() if cfg.get('warm')=='cold' else tuple((int(i-start),float(r.TOTALDEMAND),float(r.RRP),(float(r.RRP),)*4) for i,r in market().iloc[max(0,start-24):start].iterrows())
    s.rules=copy.deepcopy(RULES)
    if cfg.get('open'):
        s.rules.update(open=True,retry_max=cfg.get('retry_max',1),retry_every_h=cfg.get('retry_every_h',3),release_check=cfg.get("release_check",True))
    s.rules["auction_cost"]*=cfg.get("inquiry",1.)
    s.rules["transfer_aud_GB"]=[v*cfg.get("transfer",1.) for v in s.rules["transfer_aud_GB"]]
    s.jobs=tuple(adapted(j,s,ds,cfg) for j in s.jobs)
    # Any longer contracts receive a separate, post-window settlement extension.
    from sites import profile
    profile(s,cfg,ds)
    last=int(np.ceil(max(q.hard for q in s.jobs)))
    if last>s.T:
        s.T=last
        idx=market().iloc[start:start+s.T]
        assert len(idx)==s.T
        s.demand=idx.TOTALDEMAND.to_numpy();s.rrp=idx.RRP.to_numpy()
    return s

@dataclass(frozen=True,slots=True)
class Contract(Job):
    reserve:float
    contract:float
    tier:str

@lru_cache(None)
def estimates(ds):
    p=pd.read_parquet(ROOT/'V2'/f'pred_{ds}.parquet')
    p['job_id']=p.job_id.astype(str)
    return p.set_index('job_id').to_dict('index')

def terms(j,e,b,r,tier='Original',price=1.,wait=4.,grace=24.,delay=1.,term=1.25):
    x=b*price*j.gpu
    assert min(e,b,r)>0 and term>=delay
    return Contract(j.id,j.owner,j.arrival,j.gpu_type,j.gpu,e,j.earliest,j.arrival+b+wait,
              j.arrival+b+wait+grace,x,x*delay/grace,x*term,j.input_gb,j.output_gb,j.mobile,r,b,tier)

def adapted(j,s,ds,cfg):
    if j.arrival<s.w or 'pred' not in cfg:return j
    q=estimates(ds)[j.id]
    assert abs(q['arrival']-j.arrival-s.offset)<1e-6
    e=float(q[cfg['pred']])
    if cfg.get('freeze'):
        return Contract(**{k:getattr(j,k) for k in Job.__dataclass_fields__ if k!='est'},est=e,reserve=e,contract=j.est,tier='Original')
    if cfg.get("terms"):return split_terms(j,e,q,s,ds,cfg)
    return terms(j,e,e,e)

SERV=json.loads((ROOT/'configs/services.json').read_text())
@lru_cache(None)
def norm(ds):return json.loads((ROOT/'V3/calibration.json').read_text())[ds]['norm']
def split_terms(j,e,q,s,ds,cfg):
    m=cfg['terms']; r=max(e,q[SERV['reserve']])
    quantum=SERV['billing_quantum_h']
    b=float(np.ceil((q['q50']+q['q85'])/2/quantum)*quantum)
    if m=='reserve':return terms(j,e,e,r)
    if m in ('bill','price'):
        a=terms(j,e,b,e if m=='price' else r)
        return replace(a,due=j.arrival+e+4,hard=j.arrival+e+28)
    u=np.random.default_rng([s.meta['seed'],SERV['class_stream'],int(j.id)]).random()
    idx=int(np.searchsorted(np.cumsum(cfg.get('probs',SERV['prob'])),u))
    price=SERV['price'][idx]*SERV['base_aud_per_h']
    if m=='norm':price*=norm(ds)
    a=terms(j,e,b,r,SERV['names'][idx],price,SERV['wait'][idx],SERV['grace'][idx],SERV['late'][idx],SERV['termination'][idx])
    if m=='fixed_income':
        return replace(a,revenue=e,penalty_rate=e/SERV['grace'][idx],termination=1.25*e,contract=e)
    if m=='same_income':
        return replace(a,revenue=e,penalty_rate=e*SERV['late'][idx]/SERV['grace'][idx],termination=e*SERV['termination'][idx])
    return a
