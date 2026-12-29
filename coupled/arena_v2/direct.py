"""Conditional one-step price tests along feedback-on trajectories. No feedback into live agents."""
import gzip, hashlib, json, os, time, sys
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from agents import Agent
from extra import DelayedFeedback
from engine import ROOT, DESIGN, build, engine
from grid6 import make_power
from planning import options
from evolve import jsonable

OUT=ROOT/'direct'
ARMS=['v24','v25peak']
LIMITS=[1e-8, .01, .1, 1.]

def shadow(real, fixed):
    """Copy exactly the read set of the adaptive policy. Only bid() writes an event."""
    alt=Agent.__new__(Agent)
    for name in ('dc','kind','queries','success','rate_total','weights','predictor','rng'):
        setattr(alt,name,deepcopy(getattr(real,name)))
    alt.grid=fixed
    alt.c=deepcopy(real.c)
    alt.events={}
    return alt

def describe_bid(b):
    return (None,None) if b is None else (b.price,b.start)

def compare(b,c):
    return dict(withdraw=int((b is None)!=(c is None)),
        price=int(b.price!=c.price) if b and c else None,
        start=int(abs(b.start-c.start)>1e-7) if b and c else None)

def guard(real):
    return (real.queries,real.success,real.rate_total,tuple(real.weights),tuple(real.events),
            repr(real.rng.bit_generator.state),len(real.inbox))

def install(a):
    """No access to market outcomes, hidden execution durations or future metering."""
    fixed=make_power(dict(a.s.cfg,grid='feeder_fixed'),a.s)
    test_begin=a.s.w
    rows=[]
    pending={}
    class Probe(DelayedFeedback):
        def outsource(self,v,j):
            if v.now<test_begin:return super().outsource(v,j)
            assert self.grid.mode=='hybrid' and self.grid.limit==fixed.limit
            assert self.kind=='adaptive'
            before=guard(self)
            alt=shadow(self,fixed)
            off,no,coff=alt.outsource(v,j)
            assert guard(self)==before
            on,yes,con=super().outsource(v,j)
            assert (on is None)==(off is None)
            opt_on=con['fallback']-con['ask_expected']
            opt_off=coff['fallback']-coff['ask_expected']
            asked=int(no!=yes)
            # Only count local start changes if both would retain the job, with
            # a real slot available. Compare the two starts under the on prices.
            local=bool(on and not no and not yes)
            shifted=int(abs(on.start-off.start)>1e-7) if local else None
            loss=0. if local else None
            if shifted:
                points=options(v,j,self.c,self.grid)
                alt_on=next(p for p in points if abs(p.start-off.start)<1e-10)
                loss=alt_on.cost-on.cost
                assert loss>=-1e-8
            rows.append(dict(event='owner',job_id=j.id,time=v.now-test_begin,dc=self.dc+1,
                ask_on=int(yes),ask_off=int(no),ask=asked,ask_gain=abs(opt_on) if asked else 0.,
                ask_delta_on=opt_on,ask_delta_off=opt_off,
                local=shifted,local_gain=loss,local_on=on.start-v.now if local else None,
                local_off=off.start-v.now if local else None))
            return on,yes,con

        def participation(self,v,r):
            if v.now<test_begin:return super().participation(v,r)
            before=guard(self)
            alt=shadow(self,fixed)
            no=alt.participation(v,r)
            assert guard(self)==before
            yes=super().participation(v,r)
            if yes:pending[self.dc,r.id]=no
            rows.append(dict(event='invitation',job_id=r.id,time=v.now-test_begin,dc=self.dc+1,
                join_on=int(bool(yes)),join_off=int(bool(no)),join=int(bool(yes)!=bool(no))))
            return yes

        def bid(self,v,r,names,opts):
            if v.now<test_begin:return super().bid(v,r,names,opts)
            before=guard(self)
            other=pending.pop((self.dc,r.id))
            alt=shadow(self,fixed)
            # Fixed menu uses the same physical start choices. Recompute every
            # seller-side operating cost with the alternate price map.
            possible={o.start:o for o in options(v,r,alt.c,alt.grid,remote=True)}
            same=tuple(possible[o.start] for o in opts)
            fixed_bid,cr=alt.bid(v,r,names,same)
            natural=None
            if other:
                natural=alt.bid(v,r,names,other)[0] if other!=same else fixed_bid
            assert guard(self)==before
            real,report=super().bid(v,r,names,opts)
            assert [(o['price'],o['start']) for o in report['candidates']]==[(o['price'],o['start']) for o in cr['candidates']]
            assert report['joint']==cr['joint'] and report['weights']==cr['weights']
            c1=report['index'];c0=cr['index']
            loss=report['chosen_gain']-report['candidates'][c0]['gain']
            reverse=cr['chosen_gain']-cr['candidates'][c1]['gain']
            assert min(loss,reverse)>-1e-8
            q,t=describe_bid(real);p,u=describe_bid(fixed_bid)
            row=dict(event='registered',job_id=r.id,time=v.now-test_begin,dc=self.dc+1,
                     names='/'.join(str(i+1) for i in names),n_names=len(names),on_price=q,off_price=p,
                     on_start=t-v.now if t is not None else None,off_start=u-v.now if u is not None else None,
                     gain=loss,reverse_gain=reverse,action=int(c1!=c0),**compare(real,fixed_bid))
            if other:
                row.update({'native_'+key:val for key,val in compare(real,natural).items()})
                row['native_price_off'],row['native_start_off']=describe_bid(natural)
                if row['native_start_off'] is not None:row['native_start_off']-=v.now
            rows.append(row)
            return real,report

    for a0 in a.players:
        assert type(a0) is DelayedFeedback
        a0.__class__=Probe
    return rows,pending

def hash_records(market,ledger,meters):
    digest=hashlib.sha256()
    digest.update(json.dumps(market,sort_keys=True,allow_nan=False).encode())
    digest.update(pd.util.hash_pandas_object(ledger,index=False).values.tobytes())
    for k in sorted(meters):
        digest.update(meters[k].tobytes())
    return digest.hexdigest()

def check(run,expected):
    folder=ROOT/'runs'/run['arm']/f"{run['dataset']}_{run['offset']}"/str(run['seed'])
    if not (folder/'metrics.json').exists():return 'pending'
    with gzip.open(folder/'market.jsonl.gz','rt') as f:market=[json.loads(line) for line in f]
    j=pd.read_parquet(folder/'jobs.parquet')
    with np.load(folder/'grid.npz') as z:
        h={k:z[k] for k in z.files if k not in ('base_series','dt','limits')}
    assert hash_records(market,j,h)==expected,(run,'replay mismatch')
    return 'match'

def fire(task):
    tag,ds,o,seed,small=task
    t=time.monotonic()
    key=dict(arm=tag,dataset=ds,offset=o,seed=seed)
    s=build(DESIGN['arms'][tag],ds,o,seed)
    if small:s.jobs=tuple([j for j in s.jobs if j.arrival<s.w][-8:]+[j for j in s.jobs if j.arrival>=s.w][:235])
    a=engine(s)
    rows,pending=install(a)
    j,h=a.run()
    m=[jsonable({k:v for k,v in r.items() if k!='decisions'}) for r in a.rounds if r['time']>=s.w]
    assert not pending
    assert len([r for r in rows if r['event']=='owner'])==len(m)
    assert len([r for r in rows if r['event']=='invitation'])==3*sum('request' in x for x in m)
    assert len([r for r in rows if r['event']=='registered'])==sum(len(x.get('participants',[])) for x in m)
    signature=hash_records(m,j,h)
    if small:
        ref=engine(s)
        j0,h0=ref.run()
        m0=[jsonable({k:v for k,v in r.items() if k!='decisions'}) for r in ref.rounds if r['time']>=s.w]
        assert hash_records(m0,j0,h0)==signature
        return len(rows)
    status=check(key,signature)
    frame=pd.DataFrame(rows).assign(**key)
    frame.to_csv(OUT/'parts'/f'{tag}_{ds}_{o}_{seed}.csv',index=False)
    return dict(**key,sha256=signature,status=status,elapsed=time.monotonic()-t)

def launch(smoke):
    tasks=[(tag,ds,o,seed,smoke) for tag in ARMS for ds,offs in DESIGN['windows'].items()
       for o in (offs[:1] if smoke else offs) for seed in ([101] if smoke else DESIGN['seeds'])]
    (OUT/'parts').mkdir(parents=True,exist_ok=True)
    completed=[]
    with ProcessPoolExecutor(int(os.getenv('WORKERS',6))) as pool:
        futures={pool.submit(fire,t):t for t in tasks}
        for f in as_completed(futures):
            result=f.result()
            print(futures[f],result,flush=True)
            completed.append(result)
    if not smoke:
        pd.DataFrame(completed).sort_values(['arm','dataset','offset','seed']).to_csv(OUT/'hashes.csv',index=False)


def summarize():
    keys=['arm','dataset','offset','seed']
    z=pd.read_csv(OUT/'hashes.csv')
    assert len(z)==40 and not z.duplicated(keys).any()
    z['status']=[check(x,x['sha256']) for x in z.to_dict('records')]
    z.to_csv(OUT/'hashes.csv',index=False)
    frames=[pd.read_csv(OUT/'parts'/f'{r.arm}_{r.dataset}_{r.offset}_{r.seed}.csv') for r in z.itertuples()]
    x=pd.concat(frames,ignore_index=True)
    assert not x.duplicated(keys+['event','job_id','dc']).any()
    x.to_csv(OUT/'events.csv.gz',index=False)
    assert x.ask.notna().sum()==18180
    measures={'ask':'ask_gain','local':'local_gain','join':None,
        'withdraw':'gain','price':'gain','start':'gain','action':'gain',
        'native_withdraw':None,'native_price':None,'native_start':None}
    out=[]
    for n,title in [(2,'summary'),(4,'by_run')]:
        rows=[]
        for ids,v in x.groupby(keys[:n]):
            for m,g in measures.items():
                w=v[v[m].notna()]
                flips=w[w[m]==1]
                row=dict(zip(keys[:n],ids))
                row.update(metric=m,n=len(w),flips=len(flips),pct=(100*len(flips)/len(w) if len(w) else np.nan))
                if g is not None:
                    losses=flips[g]
                    assert np.isfinite(losses).all() and (losses>=-1e-8).all()
                    row.update(median_gain=losses.median(),maximum_gain=losses.max(),**{
                        'gt_'+str(u):int((losses>u).sum()) for u in LIMITS})
                rows.append(row)
        table=pd.DataFrame(rows)
        table.to_csv(OUT/(title+'.csv'),index=False)
        if n==2:print(table.round(6).to_string(index=False))
    print(z.groupby(['arm','status']).size())
    assert (z.status=='match').all(),'Frozen trajectories not available, run the comparison after production.'
    return x



def precision():
    """Event-weighted seed result with separate time windows, no imputation for empty menus."""
    from scipy.stats import t
    df=pd.read_csv(OUT/'by_run.csv')
    key=['arm','dataset','metric']
    for suffix,extra in [('seed',['seed']),('window',['offset'])]:
        tab=df.groupby(key+extra,as_index=False)[['n','flips']].sum()
        tab['pct']=100*tab.flips/tab.n.where(tab.n>0)
        tab.to_csv(OUT/f'by_{suffix}.csv',index=False)
        if suffix=='seed':
            ci=tab.groupby(key).pct.agg(['mean','std','count'])
            width=t.ppf(.975,ci['count']-1)*ci['std']/np.sqrt(ci['count'])
            ci['lo']=ci['mean']-width
            ci['hi']=ci['mean']+width
            ci.to_csv(OUT/'seed_ci.csv')
    frame=pd.read_csv(OUT/'events.csv.gz')
    picked=[]
    for (tag,ds),v in frame.groupby(['arm','dataset']):
        for label,loss in [('ask','ask_gain'),('local','local_gain'),('price','gain'),('start','gain'),('withdraw','gain')]:
            subset=v[v[label]==1]
            if not subset.empty:
                picked.append(subset.nlargest(1,loss).assign(metric=label,regret=subset[loss]))
    if picked:pd.concat(picked,ignore_index=True).to_csv(OUT/'largest_examples.csv',index=False)



def overlap():
    """Restrict to seller decisions with requests in both owner tests, holding names fixed."""
    x=pd.read_csv(OUT/'events.csv.gz')
    keys=['arm','dataset','offset','seed','job_id']
    a=x[x.event=='owner'][keys+['ask_on','ask_off']]
    b=x[x.event=='invitation'][keys+['dc','join_on','join_off']]
    b['unchanged']=(b.join_on==b.join_off).groupby([b[k] for k in keys]).transform('all')
    z=x[x.event=='registered'].drop(columns=['ask_on','ask_off','join_on','join_off'])
    z=z.merge(a,on=keys,validate='many_to_one').merge(b,on=keys+['dc'],validate='one_to_one')
    assert (z.ask_on.eq(1)&z.join_on.eq(1)).all()
    rows=[]
    for (tag,ds),m in z.groupby(['arm','dataset']):
        for label,cond in [('all',m.ask_on==1),('owner_both',m.ask_off==1),
                           ('both_and_join',(m.ask_off==1)&(m.join_off==1)),
                           ('same_roster',(m.ask_off==1)&m.unchanged)]:
            t=m[cond & m.price.notna()]
            flips=t[t.price==1]
            high=flips[flips.gain>.1]
            rows.append(dict(arm=tag,dataset=ds,group=label,n=len(t),price_change=len(flips),
                             n_unique_change=flips.job_id.nunique(),gt_01=len(high),
                             n_unique_gt_01=high.job_id.nunique(),
                             pct=100*len(flips)/len(t) if len(t) else np.nan))
    pd.DataFrame(rows).to_csv(OUT/'overlap.csv',index=False)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['smoke','run','verify'])
    op=p.parse_args().command
    if op=='verify':
        summarize()
        precision()
        overlap()
    else:
        launch(op=='smoke')
