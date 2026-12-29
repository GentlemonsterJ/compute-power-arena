"""Versioned V8 replays. Use V7's exact physical market, from arrivals to the tail."""
import argparse, traceback, json, os
from pathlib import Path
from copy import deepcopy
from time import monotonic
import numpy as np
import pandas as pd
from arena_v7 import experiment as e
from .agent import Bidder,CONFIG,CONTROL,pack
from .audit import check as audit8

ROOT=Path(__file__).resolve().parent

class Arena(e.CustomerReplay):
    def enter(self,j):
        if j.id in self.public_ids:
            for agent,book in zip(self.sellers,self.market.books):
                agent.attach_limit(book,self.q)
        super().enter(j)

    def flow_check(self):
        super().flow_check()
        row=self.supply.rows[-1]
        assert row['q']==self.q and row['closed_h']<=self.now
        prices=tuple(row[f'published{i+1}'] for i in range(4))
        for agent in self.sellers:
            agent.power.publish(self.q,row['base_price'],prices)

def play(x,p,hw,cpu,hours,arms,detail=True):
    c=dict(e.v.CFG,hours=hours,**e.CONFIG['channels']['full'],
           **{k:e.v.CONFIG[k] for k in ('block_h','keep_fraction','batch_limit','batch_min_gain')})
    visible={k:w for k,w in c.items() if k not in {'arm','policies','policy','seeds','windows','allocation'}}
    agents=[]
    for dc,arm in enumerate(arms):
        site=e.Site(dc,'fp',deepcopy(visible),p.seed,deepcopy(e.v.PRICES))
        site.public=Bidder(site,arm,p.dataset,p.offset_h,hw,detail)
        site.rights=frozenset(e.v.CONFIG['stages']['full'])
        agents.append(site)
    sim=Arena(x.copy(),hw,cpu,p.offset_h,p.seed,agents,c,c['signal'],public_ids=e.partition(x,p.seed,p.offset_h))
    y=sim.run()
    cert,extra,meters=e.check(sim,x,y,p.offset_h)
    e.complete_empty_schema(extra,y['bids'])
    y.update(extra)
    for site in sim.sellers:
        m=site.memory
        assert not m.pending and not site.pending and not site.trace and site.frame is None
        assert len(m.events)==len(sim.public_ids) and m.events==sim.sellers[0].memory.events
        assert len(m.settled)==len(site.feedback)
        for f,g in zip(m.settled,site.feedback):
            assert f['job_id']==g['job_id'] and f['reward']==g['reward'] and f['time']==g['time']
    cert['audit8']=audit8(y)
    q=y['quotes']
    if 'latest_meter' in q:
        b=q.dropna(subset=['latest_meter'])
        assert (b.latest_meter==b.quarter-1).all()
        assert (b.start>=b.time-1e-10).all()
    y['announcements']=pd.DataFrame(sim.sellers[0].memory.events)
    forecasts=[row for a in sim.sellers for row in a.forecasts]
    if forecasts:y['forecasts']=pd.DataFrame(forecasts)
    snapshots=[v for a in sim.sellers for v in a.examples]
    return y,cert,meters,snapshots

def jobs(suite):
    plan=e.plans('balanced').sort_values('test_orders',ascending=False)
    for p in plan.itertuples(index=False,name=None):
        r=dict(zip(plan.columns,p))
        if suite=='smoke' and (r['seed']!=101 or r['window'].endswith('W2')):continue
        if suite=='switch':
            if not r['window'].startswith('Kestrel'):continue
            for opp in ['low','up','high','down']:
                for a in ['joint','network','adaptive','prior']:
                    for dc in range(4):yield r,a,dc,opp
        elif suite=='mixed':
            for dc in range(4):
                for a in ['joint','adaptive','network','prior']:yield r,a,dc,'mixed'
        else:
            for a in CONFIG['arms']:yield r,a,-1,'self'

def run_one(t):
    from types import SimpleNamespace
    (row,arm,dc,opp),suite,name,hours=t
    p=SimpleNamespace(**row)
    detail=suite in ('smoke','main')
    place=ROOT/'runs'/name/f'{p.dataset}_{p.offset_h}'/str(p.seed)/opp/(arm if dc<0 else f'{arm}_dc{dc+1}')
    place.mkdir(parents=True,exist_ok=True)
    if (place/'ok.json').exists():
        old=json.loads((place/'ok.json').read_text())
        if old['source']!=fingerprint():raise RuntimeError('changed code: choose a new --name')
        if old['hours']!=hours:raise ValueError('different duration')
        return 'cache '+str(place.relative_to(ROOT))
    try:
        start=monotonic()
        a='fp' if arm=='v7_fp' else arm
        roles=[a]*4
        if dc>=0:
            roles=[opp]*4
            if opp=='mixed':roles=[('park','fp','ewa','park')[(i-dc-1)%4] for i in range(4)]
            roles[dc]=a
        x=e.v.inputs(p.dataset,p.offset_h,p.seed,hours).copy()
        with e.layout_in_worker(p.dataset,p.offset_h,e.alternatives(p.dataset,p.offset_h)[p.layout]) as (hw,cpu):
            y,audit,meters,examples=play(x,p,hw,cpu,hours,roles,detail)
        match=False
        if hours==168:
            base=e.HERE/'runs/A'/p.layout/f'{p.dataset}_{p.offset_h}'/str(p.seed)/'fp'
            keys=['job_id','arrival','actual','public','budget','frozen_owner','due','hard','contract','est','reserve']
            if (base/'jobs.parquet').exists():
                pd.testing.assert_frame_equal(pd.read_parquet(base/'jobs.parquet',columns=keys),y['jobs'][keys],check_exact=True,check_dtype=False)
            else:
                from release_inputs import verify_path
                verify_path(y['jobs'],p.dataset,p.offset_h,p.seed,hours,keys)
            if arm=='v7_fp':
                for key in ['jobs','bids','grid','ledger','centers']:
                    pd.testing.assert_frame_equal(pd.read_parquet(base/(key+'.parquet')),y[key],check_exact=True,check_dtype=False)
                match=True
        ctx=dict(window=p.window,layout=p.layout,seed=p.seed,arm=arm,target=dc+1,opp=opp)
        m,sites=e.metrics(y,ctx,hours,audit,meters)
        m['focal_profit']=m['profit'] if dc<0 else sites[dc]['profit']
        m['rival_profit']=(m['profit_total']-m['focal_profit'])/3
        m['multi_pct']=100*m['public_multi']/m['public_n'] if m['public_n'] else None
        m['served_pct']=100*m['awarded']/m['public_n'] if m['public_n'] else None
        q=y['quotes']
        u=q[q.public] if dc<0 else q[q.public & q.dc.eq(dc)]
        if 'win_p' in u and len(u):
            pwin=u.win_p.to_numpy(float); outcome=u.observed_win.to_numpy(float)
            m.update(brier=float(np.mean((pwin-outcome)**2)),win_hat=pwin.mean(),win_seen=outcome.mean())
        m['mean_bid']=float(u.unit_price.mean()) if len(u) else None
        save=set(y) if detail else {'jobs','quotes','feedback','grid','orders','bids','ledger','sales','centers','announcements'}
        for key in sorted(save):
            d=y[key]
            d.to_parquet(place/(key+'.parquet'),index=False,compression='zstd')
        if examples:(place/'examples.jsonl').write_text('\n'.join(examples)+'\n')
        hashes={f.name:e.digest(f) for f in place.iterdir() if f.suffix in ('.parquet','.jsonl')}
        e.write(place/'ok.json',dict(source=fingerprint(),hours=hours,seconds=monotonic()-start,roles=roles,
                    metrics=m,centers=sites,cert=audit,checksums=hashes,parity=match))
        return f'{p.window} {p.seed} {opp} {arm} {dc+1} profit={m["focal_profit"]:.2f} time={monotonic()-start:.2f}'
    except BaseException:
        (place/f'failed_{os.getpid()}.log').write_text(traceback.format_exc())
        raise

def fingerprint():
    return {f:e.digest(ROOT/f) for f in ['run.py','agent.py','demand.py','config.json','power.py','memory.py','audit.py']}

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('suite',choices=['smoke','main','switch','mixed'])
    parser.add_argument('--name');parser.add_argument('--workers',type=int,default=12)
    parser.add_argument('--arms',nargs='+');parser.add_argument('--seeds',type=int,nargs='+')
    parser.add_argument('--windows',nargs='+')
    args=parser.parse_args()
    name=args.name or args.suite
    hours=24 if args.suite=='smoke' else 168
    tasks=[(j,args.suite,name,hours) for j in jobs(args.suite) if (not args.arms or j[1] in args.arms)
           and (not args.seeds or j[0]['seed'] in args.seeds) and (not args.windows or j[0]['window'] in args.windows)]
    if not tasks:raise ValueError('no tasks')
    d=ROOT/'runs'/name
    d.mkdir(parents=True,exist_ok=True)
    e.write(d/f'plan_{os.getpid()}.json',dict(source=fingerprint(),config=CONFIG,args=vars(args),tasks=tasks))
    failed=0;ts=monotonic()
    print('paths',len(tasks),flush=True)
    with e.ProcessPoolExecutor(max_workers=min(len(tasks),args.workers),mp_context=e.mp.get_context('fork')) as pool:
        for i,f in enumerate(e.as_completed([pool.submit(run_one,t) for t in tasks])):
            try:print(i+1,round(monotonic()-ts),f.result(),flush=True)
            except Exception:
                failed+=1
                if failed<4:traceback.print_exc()
    if failed:raise RuntimeError(f'{failed} failed paths')
