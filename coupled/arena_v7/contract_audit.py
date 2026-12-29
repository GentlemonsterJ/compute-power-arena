"""Offline reconstruction check for public contract caps. Never imported into the simulator."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from .results import BASE, METHODS, read

S=read(BASE.parent/'benchmark_v2/configs/services.json')
def unit(values,field):
    key=dict(zip(S[field],S['price']))
    assert len(key)==len(S[field])
    return values.round(5).map(key)*S['base_aud_per_h']

def one(path):
    phase=path.relative_to(BASE/'runs').parts[0]
    def load(name,cols):
        return pd.read_parquet(path/(name+'.parquet'),columns=cols.split(),use_threads=False)
    m,_=read(path/'metrics.json')
    jobs=load('jobs','job_id arrival public contract budget').query('arrival>=0 and public').set_index('job_id',verify_integrity=True)
    announced=load('prebid','job_id dc termination due hard').query('dc==0').set_index('job_id',verify_integrity=True).loc[jobs.index]
    t=unit(announced.termination,'termination')*jobs.contract
    g=unit(announced.hard-announced.due,'grace')*jobs.contract
    q=load('quotes','job_id public observation').query('public')
    states=[json.loads(r)['obs'] for r in q.observation]
    # Denormalize only the actual visible vector, then snap to the published billing interval.
    quantum=S['billing_quantum_h']
    hours=np.rint(np.array([o[2] for o in states])*24/quantum)*quantum
    price=unit(pd.Series([o[7] for o in states],dtype=float),'termination').values
    ref=jobs.loc[q.job_id,'budget'].values
    assert len(q)==m['public_bids'] and len(jobs)==m['public_n']
    return dict(phase=phase,window=m['window'],seed=m['seed'],arm=path.name,public_n=len(jobs),
                from_termination=int(t.sub(jobs.budget).abs().lt(1e-8).sum()),
                from_grace=int(g.sub(jobs.budget).abs().lt(1e-8).sum()),public_bids=len(q),
                from_vector=int(np.sum(np.abs(ref-hours*price)<1e-8)))
if __name__=='__main__':
    paths=sorted(p.parent for h in ('A','B') for p in (BASE/'runs'/h).glob('*/*/*/*/verified.json') if p.parent.name in METHODS)
    assert len(paths)==280
    with ThreadPoolExecutor(max_workers=5) as pool:
        out=pd.DataFrame(pool.map(one,paths))
    out.to_csv(BASE/'results/contract_audit.csv',index=False)
    print(out.query('phase=="A" and arm=="fp"')[['public_n','from_termination','from_grace']].sum())
    print(out[['public_bids','from_vector']].sum())
