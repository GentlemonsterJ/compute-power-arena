"""Train only on pretest trajectories, then evaluate fresh independent DCs."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from copy import deepcopy
import json
from pathlib import Path
from time import monotonic
import traceback
import numpy as np
import pandas as pd
import torch
from arena_v6.half_pricing.runner import (v,Site,CONFIG,partition,CustomerReplay,
    check,metrics,digest,alternatives,layout_in_worker)
from .mahrl import C
from . import history
from .policy import network,LearnedSeller
HERE=Path(__file__).parent.resolve()
KIND=['mahrl','dron','nfsp','decstream','fp']
PLAN=pd.read_csv(HERE/'evaluation_plan.csv')
OLD=HERE.parent/'half_pricing/results/full'

def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,default=lambda x:x.item(),ensure_ascii=False))

def nets(kind,ds,seed,salt=0):
    if kind in ('decstream','fp'):return []
    return [network(kind,int(np.random.SeedSequence([seed,i,int(ds=='alibaba'),salt]).generate_state(1)[0])) for i in range(4)]

def play(ds,off,seed,kind,models,x,hours,hw,cpu,phase):
    flags=CONFIG['channels'][C['channels']]
    c=dict(v.CFG,hours=hours,**flags,**{k:v.CONFIG[k] for k in ('block_h','keep_fraction','batch_limit','batch_min_gain')})
    if phase!='test':c['tail']=history.TAIL_H
    visible={k:w for k,w in c.items() if k not in {'arm','policies','policy','seeds','windows','allocation'}}
    Agent=Site
    if kind=='decstream':
        from .decstream import DecStreamSite
        Agent=DecStreamSite
    agents=[Agent(i,'fp',deepcopy(visible),seed,deepcopy(v.PRICES)) for i in range(4)]
    for i,a in enumerate(agents):
        if models:a.public=LearnedSeller(a,models[i],kind,phase=='train')
        a.rights=frozenset(v.CONFIG['stages']['full'])
    pub=partition(x,seed,off)
    sim=CustomerReplay(x.copy(),hw,cpu,off,seed,agents,c,c['signal'],public_ids=pub)
    y=sim.run()
    audit,extra,meters=check(sim,x,y,off)
    if kind=='decstream':
        extra['llm']=pd.DataFrame([r for a in agents for r in a.llm_log])
    stats=[s.finish() for s in sim.sellers] if models else []
    audit.update(phase=phase,arm=kind,public_policies=[s.method for s in sim.sellers])
    return {**y,**extra},audit,meters,stats

def train(task):
    ds,seed,kind,root,episodes=task
    dest=root/kind/'fit'/ds/str(seed)
    if (dest/'trained.json').exists():
        rec=json.loads((dest/'trained.json').read_text())
        assert rec['episodes']==episodes
        for name,h in rec['hashes'].items(): assert digest(dest/name)==h
        return str(dest)+' verified skip'
    dest.mkdir(parents=True,exist_ok=True)
    t=monotonic()
    models=nets(kind,ds,seed)
    records=[]
    for ep in range(1,episodes+1):
        for phase in (['train','validation'] if ep in C['validation_at'] or ep==episodes else ['train']):
            sample=seed+(ep-1)*C['training_seed_stride'] if phase=='train' else seed+999983
            x,hours,off=history.inputs(ds,phase,sample)
            hw,cpu=history.hardware(ds,phase)
            y,audit,meters,stats=play(ds,off,sample,kind,models,x,hours,hw,cpu,phase)
            m,dc=metrics(y,dict(window=phase,seed=seed,layout='past',arm=kind),hours,audit,meters)
            for i,r in enumerate(dc):
                records.append(dict(**r,episode=ep,sample_seed=sample,dataset=ds,**stats[i],
                                    audit_error=audit['reward_error'],verified=audit['verified']))
            pd.DataFrame(records).to_csv(dest/'learning.csv',index=False)
            if ep==episodes:
                y['quotes'].to_parquet(dest/(phase+'_quotes.parquet'),index=False)
                y['feedback'].to_parquet(dest/(phase+'_feedback.parquet'),index=False)
            print(ds,seed,kind,phase,ep,'bids',m['public_bids'],'awards',m['awarded'],
                  'public_margin',round(m['public_margin'],2),'elapsed',round(monotonic()-t,1),flush=True)
    names=[]
    for i,n in enumerate(models):
        name=f'dc{i+1}.pt'
        n.save(dest/name)
        names.append(name)
    write(dest/'trained.json',dict(seed=seed,dataset=ds,arm=kind,episodes=episodes,
            seconds=monotonic()-t,hashes={n:digest(dest/n) for n in names},config=C))
    return str(dest)

def evaluate(task):
    p,kind,root=task
    ds,off,seed,layout=p.dataset,p.offset_h,p.seed,p.layout
    dest=root/kind/'paths'/layout/f'{ds}_{off}'/str(seed)
    if (dest/'verified.json').exists():
        audit=json.loads((dest/'verified.json').read_text())
        for name,h in audit['hashes'].items():assert digest(dest/name)==h
        return json.loads((dest/'metrics.json').read_text())
    dest.mkdir(exist_ok=True,parents=True)
    t=monotonic()
    models=nets(kind,ds,seed,off)
    if models:
        d=root/kind/'fit'/ds/str(seed)
        meta=json.loads((d/'trained.json').read_text())
        for i,net in enumerate(models):
            f=d/f'dc{i+1}.pt'
            assert digest(f)==meta['hashes'][f.name]
            net.load(f)
    x=v.inputs(ds,off,seed,p.hours)
    with layout_in_worker(ds,off,alternatives(ds,off)[layout]) as (hw,cpu):
        y,audit,meters,_=play(ds,off,seed,kind,models,x,p.hours,hw,cpu,'test')
    # The prior policy's ledger is opened only after the trajectory has ended.
    old=OLD/layout/f'{ds}_{off}'/str(seed)/'fp'
    cols=['job_id','arrival','actual','public','budget','frozen_owner','due','hard','contract']
    ref=pd.read_parquet(old/'jobs.parquet',columns=cols)
    pd.testing.assert_frame_equal(y['jobs'][cols],ref,check_dtype=False,check_exact=True)
    ctx=dict(window=p.window,seed=seed,layout=layout,arm=kind)
    m,dc=metrics(y,ctx,p.hours,audit,meters)
    if models:audit['trained']=meta['hashes']
    if kind=='fp':
        prior=pd.read_csv(OLD/'market.csv')
        q=prior.loc[(prior.window==p.window)&(prior.layout==layout)&(prior.seed==seed)&(prior.arm=='fp')].iloc[0]
        for k in ('profit','coverage','public_multi','gpu_util','delivery_cost','awarded'):
            np.testing.assert_allclose(q[k],m[k],atol=1e-8,rtol=1e-12)
    for name,df in y.items():df.to_parquet(dest/(name+'.parquet'),index=False,compression='zstd')
    write(dest/'metrics.json',[m,dc])
    audit.update(seconds=monotonic()-t,window=p.window,layout=layout,paired_inputs=True)
    audit['hashes']={f.name:digest(f) for f in list(dest.glob('*.parquet'))+[dest/'metrics.json']}
    write(dest/'verified.json',audit)
    return m,dc

def batch(tasks,fn,workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fs={pool.submit(fn,t):t for t in tasks}
        for i,f in enumerate(as_completed(fs),1):
            try:
                yield f.result()
                print(fn.__name__,i,'/',len(tasks),flush=True)
            except Exception:
                print('FAILED',fs[f],flush=True)
                traceback.print_exc()
                raise

def main():
    p=argparse.ArgumentParser()
    p.add_argument('kind',choices=KIND)
    p.add_argument('--root',type=Path,default=HERE/'results')
    p.add_argument('--workers',type=int,default=10)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--stage',choices=('all','fit','evaluate'),default='all')
    args=p.parse_args()
    torch.set_num_threads(1)
    root=args.root.resolve()/('smoke' if args.smoke else '')
    kind=args.kind
    (root/kind).mkdir(exist_ok=True,parents=True)
    plan=PLAN
    if args.smoke:plan=PLAN[PLAN.seed==101].groupby('dataset').head(1)
    if args.stage!='evaluate' and kind not in ('fp','decstream'):
        tasks=[(ds,s,kind,root,1 if args.smoke else C['episodes']) for ds,s in
               plan[['dataset','seed']].drop_duplicates().itertuples(index=False,name=None)]
        list(batch(tasks,train,args.workers))
    if args.stage!='fit':
        tasks=[(p,kind,root) for p in plan.itertuples(index=False,name='P')]
        # Use Pandas' built-in namespace-free transport across worker processes.
        from types import SimpleNamespace
        tasks=[(SimpleNamespace(**r._asdict()),k,d) for r,k,d in tasks]
        out=list(batch(tasks,evaluate,args.workers))
        out_m=pd.DataFrame([m for m,_ in out]).sort_values(['window','layout','seed'])
        out_c=pd.DataFrame([r for _,dc in out for r in dc]).sort_values(['window','layout','seed','dc'])
        assert len(out_m)==len(plan) and len(out_c)==4*len(plan)
        out_m.to_csv(root/kind/'market.csv',index=False)
        out_c.to_csv(root/kind/'centers.csv',index=False)
        print('PASS',kind,len(plan),'matched paths',flush=True)
if __name__=='__main__':main()
