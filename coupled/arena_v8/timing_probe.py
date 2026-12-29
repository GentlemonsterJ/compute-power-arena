"""Offline changes to beliefs about a single rival's public start, never to contracts.

Examples from coupled/ after sourcing arena_v7/env.sh:
    "$PY" -m arena_v8.timing_probe --workers 4
All target bids use V8's normal joint policy. Action-value and meter effects
are model forecasts, not alternative realized revenues or equilibrium responses.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
import numpy as np
import pandas as pd

from . import run as sim
from .agent import Bidder, choose, PRICES
from .run import ROOT, e

OUT=ROOT/'timing'
EPS=1e-8
THRESHOLDS=(1e-6,.001,.01,.05,.1)


def public_bounds(awards, idx, now, cap):
    """Earliest/latest starts satisfying known estimated GPU overlaps only."""
    task=awards[idx]
    length=task['est']
    lo, hi=now, task['due']-length
    original=task['start']
    if original<lo-EPS or original>hi+EPS:
        raise ValueError('source promise outside public window')
    # Collect saturated half-open intervals among the other public commitments.
    changes={}
    for j,a in enumerate(awards):
        if j==idx or a['winner']!=task['winner'] or a['start'] is None:
            continue
        left=max(lo,a['start'])
        right=min(hi+length,a['start']+a['est'],a['hard'])
        if left<right:
            changes[left]=changes.get(left,0)+a['gpu']
            changes[right]=changes.get(right,0)-a['gpu']
    earliest,latest=lo,hi
    previous=lo
    active=0
    blocked=[]
    for edge,delta in sorted(changes.items()):
        if previous<edge and active+task['gpu']>cap:
            blocked.append((previous,edge))
        active+=delta
        previous=edge
    # A proposed start s conflicts with [a,b) iff a-est < s < b.
    for a,b in blocked:
        if original<b-EPS and original+length>a+EPS:
            return None
        if earliest<b-EPS and earliest+length>a+EPS:
            earliest=b
    for a,b in reversed(blocked):
        if latest<b-EPS and latest+length>a+EPS:
            latest=a-length
    if earliest>original+EPS or latest<original-EPS:
        raise ValueError('inconsistent public capacity')
    return earliest,latest


def diagnostics(site,v,r,p,k,t,values,margin,indices):
    starts,raw,keep=site.options
    awards=site.memory.awards
    prior=site.fc
    old=float(values[k])
    # Independent recomputation of the original optimum from the frozen menu.
    net=keep[:,None]*r.hours*PRICES[None,:]-site.cost[:,None]
    objectives=net*p
    if abs(old-objectives.max())>EPS or abs(old-objectives[t,k])>EPS:
        raise ValueError('source action mismatch')
    newest={}
    for idx in range(len(awards)-1,-1,-1):
        a=awards[idx]
        if a['start'] is not None and a['start']>v.now+EPS and a['winner']!=site.dc:
            newest.setdefault(a['winner'],idx)
        if len(newest)==3:break
    shared=dict(job_id=r.id,dc=site.dc+1,time=v.now,round=len(site.memory.events)+1,
                baseline_price=PRICES[k],baseline_start=starts[t],baseline_bill=prior['cost'][t],
                baseline_value=old,num_candidates=len(starts),prior_weight=site.weight)
    for rival in range(4):
        if rival==site.dc:continue
        row=dict(shared,rival=rival+1)
        idx=newest.get(rival)
        if idx is None:
            yield dict(row,status='no_future_commitment')
            continue
        a=awards[idx]
        row.update(affected=a['job_id'],announced_at=a['now'],orig=a['start'],deadline=a['due'],
                   rival_est=a['est'],rival_cards=a['gpu'])
        bounds=public_bounds(awards,idx,v.now,site.power.cap[rival])
        if bounds is None:
            yield dict(row,status='source_public_conflict')
            continue
        for direction,when in zip(('early','late'),bounds):
            shift=dict(row,direction=direction,altered=when)
            if abs(when-a['start'])<=EPS:
                yield dict(shift,status='already_at_bound')
                continue
            # Reuse no simulator state beyond the site's public log, own immutable
            # view and award probabilities. Only the copied announcement's start moves.
            alt_awards=list(awards)
            alt_awards[idx]={**a,'start':when}
            fc=site.power.predict(v,alt_awards,starts,r.est,r.gpu,'full')
            costs=fc['cost']+site.opp+site.bias*r.hours
            u,b,val,_,_=choose(starts,keep,costs,r.hours,p)
            passed=val[u]<=0.
            revised=max(float(val[u]),0.)
            prior_action=float(p[k]*(r.hours*PRICES[k]*keep[t]-costs[t]))
            regret=revised-prior_action
            if regret<-EPS:raise ValueError('negative optimized gain')
            regret=max(0.,regret)
            delta=fc['prices'][:,site.dc]-prior['prices'][:,site.dc]
            yield dict(shift,status='tested',new_price=None if passed else PRICES[u],
                       new_start=None if passed else starts[b],new_value=revised,pass_new=passed,
                       new_bill_for_original=fc['cost'][t],old_action_in_new=prior_action,
                       predicted_loss=regret,change_vs_original=revised-old,
                       mean_price_delta_abs=np.mean(abs(delta)),peak_price_delta_abs=max(abs(delta)),
                       any_bill_change=bool(np.max(abs(fc['cost']-prior['cost']))>EPS),
                       bid_change=bool(not passed and u!=k),start_change=bool(not passed and b!=t),
                       action_change=bool(passed or u!=k or b!=t),
                       affected_price=bool(max(abs(delta))>EPS),
                       max_bill_delta_abs=np.max(abs(fc['cost']-prior['cost'])))


def one(row):
    p=SimpleNamespace(**row)
    d=ROOT/'runs'/'main'/f'{p.dataset}_{p.offset_h}'/str(p.seed)/'self'/'joint'
    stem=OUT/f'{p.dataset}_{p.offset_h}_{p.seed}'
    ready=stem.with_suffix('.json')
    if ready.exists():
        cert=json.loads(ready.read_text())
        assert cert['sha256']==e.digest(stem.with_suffix('.parquet')) and cert['probe']==e.digest(Path(__file__))
        return 'verified cache '+str(stem.name)
    source=json.loads((d/'ok.json').read_text())
    if source['source']!=sim.fingerprint():raise ValueError('changed official experiment')
    records=[]
    class Diagnostic(Bidder):
        def _alternative(self,v,r,p,k,t,values,margin,indices):
            result=super()._alternative(v,r,p,k,t,values,margin,indices)
            records.extend(diagnostics(self,v,r,p,k,t,values,margin,indices))
            return result
    t0=monotonic()
    x=e.v.inputs(p.dataset,p.offset_h,p.seed,168).copy()
    sim.Bidder=Diagnostic
    try:
        with e.layout_in_worker(p.dataset,p.offset_h,e.alternatives(p.dataset,p.offset_h)[p.layout]) as (hw,cpu):
            y,audit,meters,examples=sim.play(x,p,hw,cpu,168,['joint']*4,False)
    finally:
        sim.Bidder=Bidder
    checked=[]
    for k in ['jobs','orders','bids','grid','centers','ledger','sales','feedback','announcements','quotes']:
        f=d/(k+'.parquet')
        assert e.digest(f)==source['checksums'][f.name]
        ref=pd.read_parquet(f,columns=list(y[k].columns))
        if k=='announcements':
            ref['registered']=ref.registered.map(tuple)
        pd.testing.assert_frame_equal(ref,y[k],check_exact=True,check_dtype=False,check_index_type=False)
        checked.append(k)
    df=pd.DataFrame(records)
    if len(df):
        df.insert(0,'seed',p.seed)
        df.insert(0,'window',p.window)
        if 'direction' not in df:df['direction']=None  # no future public starts in this trajectory
        assert not df.duplicated(['dc','job_id','rival','direction']).any()
        assert df.groupby(['dc','job_id']).rival.nunique().eq(3).all()
        assert len(df[['dc','job_id']].drop_duplicates())==int(y['quotes'].public.sum())
    df.to_parquet(stem.with_suffix('.parquet'),index=False,compression='zstd')
    e.write(ready,dict(window=p.window,seed=p.seed,checked=checked,quotes=int(y['quotes'].public.sum()),
                       rows=len(df),seconds=monotonic()-t0,source=source['source'],probe=e.digest(Path(__file__)),
                       sha256=e.digest(stem.with_suffix('.parquet'))))
    return f'{p.window} {p.seed} rows={len(df)} tested={sum(r["status"]=="tested" for r in records)} sec={monotonic()-t0:.1f}'


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',nargs='+',type=int,default=[101,102,103,104,105])
    parser.add_argument('--windows',nargs='+')
    parser.add_argument('--workers',type=int,default=4)
    opt=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    todo=[r for r,arm,dc,opp in sim.jobs('main') if arm=='joint' and r['seed'] in opt.seeds and
          (not opt.windows or r['window'] in opt.windows)]
    todo.sort(key=lambda x:(x['seed'],x['window']))
    with ProcessPoolExecutor(max_workers=min(4,opt.workers),mp_context=e.mp.get_context('fork')) as pool:
        for job in as_completed([pool.submit(one,r) for r in todo]):print(job.result(),flush=True)
