"""Offline E01 admission audit. Run from coupled/ with benchmark_v2/env.sh.
Order rates use all public jobs. Invitation rates use four invitations per job.
The independently checked guard lower bound never enters the online replay.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
PLAN_H=24.0  # V7 forecast_h for evaluation windows; cutoff is due, not hard.


def one(meta):
    d=json.loads(meta.read_text())
    m=d['metrics']
    assert d['stage']=='E' and d['tick']==.01 and d['hours']==168 and d['cert']['verified']
    def read(name):
        f=meta.parent/(name+'.parquet')
        assert hashlib.sha256(f.read_bytes()).hexdigest()==d['checksums'][f.name]
        return pd.read_parquet(f)
    jobs=read('jobs')
    sites=read('centers').sort_values('dc')
    public=jobs[jobs.public].set_index('job_id',verify_integrity=True)
    local=jobs[~jobs.public & (jobs.arrival>=0)]
    p=read('prebid').pivot(index='job_id',columns='dc',values='reason').loc[public.index]
    o=read('orders').query('route=="public"').set_index('job_id',verify_integrity=True).loc[public.index]
    n=len(o)
    assert n==m['public_n'] and p.shape==(n,4) and p.columns.tolist()==[0,1,2,3]
    # The two other possible reasons (retention and profit gates) were not observed.
    assert p.isin(['no_slot','reserve_or_quota','quoted']).all().all()
    available=(p!='no_slot').sum(axis=1)
    quoted=(p=='quoted').sum(axis=1)
    assert quoted.eq(o.registered).all() and quoted.eq(o.valid).all()
    assert ((o.decision=='no_registration')==(quoted==0)).all()
    assert (public.arrival+public.est<=public.due).all()
    assert (public.cpu<=sites.cpus.min()).all() and (public.gpu_count<=sites.gpus.min()).all()
    # A sufficient, not necessary, reason for no_slot. Even at the latest
    # legal start, the hard-deadline guard on jobs running upon arrival blocks
    # the request. Exclude starts and ends coincident with this arrival.
    now=public.arrival.to_numpy()[:,None]
    latest=np.minimum(now+PLAN_H,(public.due-public.est).to_numpy()[:,None])
    proof=[]
    for site in sites.itertuples():
        z=jobs[(jobs.executor==site.dc)&jobs.start.notna()]
        guard=(z.start.to_numpy()<now)&(z.end.to_numpy()>now)&(z.hard.to_numpy()>latest)
        block=((guard@z.gpu_count.to_numpy()+public.gpu_count.to_numpy()>site.gpus) |
               (guard@z.cpu.to_numpy()+public.cpu.to_numpy()>site.cpus))
        assert not (block & p[site.dc].ne('no_slot').to_numpy()).any()
        proof.append(block)
    count=np.sum(proof,axis=0)
    cap=sites.gpus.sum()*d['hours']
    h={k:float((local[k]*local.gpu_count).sum()) for k in ['actual','est','reserve']}
    row=dict(window=m['window'],seed=m['seed'],public=n,physical_gpu_h=cap,
             local_actual_h=h['actual'],local_est_h=h['est'],local_reserve_h=h['reserve'],
             **{'local_'+k+'_pct':100*v/cap for k,v in h.items()})
    orders=dict(all_no_slot=available.eq(0),any_slot_but_all_reserved=(available>0)&quoted.eq(0),
                one_bid=quoted.eq(1),multi_bid=quoted.ge(2))
    assert sum(k.sum() for k in orders.values())==n
    orders.update(no_registration=quoted.eq(0),budget_rejection=o.decision.eq('over_budget'),
                  awarded=o.decision.eq('awarded'),menu_under_two=available.lt(2),
                  reserve_reduced_to_under_two=(available>=2)&quoted.lt(2),guard_proof_all_four=count==4)
    assert orders['menu_under_two'].sum()+orders['reserve_reduced_to_under_two'].sum()+orders['multi_bid'].sum()==n
    assert orders['no_registration'].sum()+orders['budget_rejection'].sum()+orders['awarded'].sum()==n
    for k,v in orders.items():
        row[k]=int(v.sum())
        row[k+'_per100_orders']=100*row[k]/n
    for key,value in [('no_slot',(p=='no_slot').sum().sum()),('reserve_or_quota',(p=='reserve_or_quota').sum().sum()),
                      ('quoted',quoted.sum()),('guard_proof',count.sum())]:
        row[key+'_n_invitations']=int(value)
        row[key+'_per100_invitations']=100*value/(4*n)
    return row


if __name__=='__main__':
    data=pd.DataFrame([one(p) for p in sorted((OUT.parent/'runs'/'main').glob('*/*/self/E01/ok.json'))])
    assert len(data)==20 and data.groupby('window').seed.apply(lambda d:sorted(d)==list(range(101,106))).all()
    means=data.drop(columns='seed').groupby('window').mean()
    data.to_csv(OUT/'seeds.csv',index=False)
    means.to_csv(OUT/'means.csv')
    print(means.T.round(3).to_string())
