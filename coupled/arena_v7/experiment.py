"""V7. Run one paired group or aligned training episodes from arrivals."""
from pathlib import Path
import argparse,json,traceback,os,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from time import monotonic
import numpy as np, pandas as pd
from arena_v6.half_pricing.runner import (v,Site,CONFIG,partition,CustomerReplay,
    check,metrics,digest,alternatives,layout_in_worker)
from arena_v6.paper_adaptations.long_run import fast_calendar
from .pricing import Pricing, ARMS, NETWORKS, GRID
HERE=Path(__file__).parent.resolve()
V6=HERE.parent/'arena_v6'
PLAN=pd.read_csv(V6/'paper_adaptations/evaluation_plan.csv')
try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
else:
    torch.set_num_threads(1)
fast_calendar.install()

def write(path,x):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=lambda z:z.item()))
    temp.replace(path)

def complete_empty_schema(extra,bids):
    # The inherited trace helper has only six fallback columns. No fabricated rows.
    schemas={'quotes':{'observation':'object','raw_price':'float64','action':'int64','start':'float64','hours':'float64','retention':'float64','forecast_cost':'float64'},
             'feedback':{'energy_cost':'float64','paid':'float64','credit':'float64','submitted':'float64','settled':'float64','action':'int64','feedback_no':'int64'}}
    for key,cols in schemas.items():
        if extra[key].empty:
            assert not bids.status.eq('valid').any()
            for col,dtype in cols.items():extra[key][col]=pd.Series(dtype=dtype)

def play(ds,off,seed,roles,x,hours,hw,cpu,ops=None,training=False,model_seed=None):
    c=dict(v.CFG,hours=hours,**CONFIG['channels']['full'],**{k:v.CONFIG[k] for k in ('block_h','keep_fraction','batch_limit','batch_min_gain')})
    if training:c['tail']=72
    visible={k:w for k,w in c.items() if k not in {'arm','policies','policy','seeds','windows','allocation'}}
    agents=[Site(i,'fp',deepcopy(visible),seed,deepcopy(v.PRICES)) for i in range(4)]
    for i,a in enumerate(agents):
        a.public=Pricing(a,roles[i],ds,off,model_seed or seed)
        a.rights=frozenset(v.CONFIG['stages']['full'])
        if ops is not None:
            from .operations import attach
            attach(a,ops[i])
    sim=CustomerReplay(x.copy(),hw,cpu,off,seed,agents,c,c['signal'],public_ids=partition(x,seed,off))
    y=sim.run()
    audit,extra,meters=check(sim,x,y,off)
    stats=[]
    if ops is not None:
        for i,o in enumerate(ops):
            stats.append(o.finish(float(y['centers'].set_index('dc').loc[i,'profit'])))
        extra['operations']=pd.DataFrame([z for o in ops for z in o.records])
    complete_empty_schema(extra,y['bids'])
    q=extra['quotes'].query('public')
    assert (q.loc[q.method.ne('park_raw'),'unit_price'].isin(GRID)).all()
    if not q.empty:assert all(len(json.loads(s)['obs'])==30 for s in q.observation)
    else:assert not y['bids'].query("owner==-1 and status=='valid'").shape[0]
    assert not any(a.pending or a.risk_pending or a.provisional for a in sim.sellers)
    audit.update(roles=roles,history='public only',controllers=stats,price_actions=len(q))
    return {**y,**extra},audit,meters

def execution(task):
    phase,folder,p,arm,hours,target=task
    ds,off,seed,layout=p.dataset,p.offset_h,p.seed,p.layout
    roles=[arm if i==target or target==-1 else 'fp' for i in range(4)]
    tag=arm if target==-1 else f'{arm}_dc{target+1}'
    rel=Path(layout)/f'{ds}_{off}'/str(seed)
    dest=folder/rel/tag
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'verified.json').exists():return 'skip '+str(dest)
    t=monotonic()
    try:
        ops=None
        if phase=='B':
            from .operations import Operations
            ops=[]
            for i,role in enumerate(roles):
                family='rl' if role in NETWORKS else ('llm' if role=='llm' else 'rule')
                o=Operations(family,seed,train=False)
                if family=='rl':
                    o.load(HERE/'business_fit'/role/ds/str(seed)/f'dc{i+1}.json')
                ops.append(o)
        x=v.inputs(ds,off,seed,hours)
        with layout_in_worker(ds,off,alternatives(ds,off)[layout]) as (hw,cpu):
            y,audit,meters=play(ds,off,seed,roles,x,hours,hw,cpu,ops)
        if hours==168:
            cols=['job_id','arrival','actual','public','budget','frozen_owner','due','hard','contract']
            archive=V6/'half_pricing/results/full'/rel/'fp/jobs.parquet'
            if archive.exists():
                ref=pd.read_parquet(archive,columns=cols)
                pd.testing.assert_frame_equal(ref,y['jobs'][cols],check_exact=True,check_dtype=False)
            else:
                from release_inputs import verify_path
                verify_path(y['jobs'],ds,off,seed,hours,cols)
            audit['input_reference_match']=True
        ctx=dict(window=p.window,seed=seed,layout=layout,arm=arm,target=target+1,phase=phase)
        m,dc=metrics(y,ctx,hours,audit,meters)
        m.update(public_multi_rate=100*m['public_multi']/m['public_n'],public_signed_rate=100*m['awarded']/m['public_n'])
        for name,z in y.items():z.to_parquet(dest/(name+'.parquet'),compression='zstd',index=False)
        write(dest/'metrics.json',[m,dc])
        write(dest/'verified.json',{**ctx,**audit,'hours':hours,'seconds':monotonic()-t,
            'hashes':{z.name:digest(z) for z in dest.glob('*.parquet')}})
        return f'{p.window} {seed} {layout} {tag}: {m["profit"]:.3f} AUD, {m["public_bids"]} bids, {monotonic()-t:.1f}s'
    except Exception:
        (dest/f'failure_{os.getpid()}.log').write_text(traceback.format_exc())
        raise

def plans(subset):
    if subset=='full':return PLAN.copy()
    if subset=='extra':return PLAN.drop(index=plans('balanced').index)
    if subset=='balanced':
        # One placement per seed, selected without looking at outcomes.
        return pd.concat([g.iloc[[(int(s)-101)%len(g)]] for (_,s),g in PLAN.groupby(['window','seed'])])
    if subset=='smoke':return PLAN.groupby('dataset').head(1)
    if subset=='first':return PLAN.groupby('window').head(1)
    if subset=='one':return PLAN.iloc[:1]
    raise ValueError(subset)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('folder')
    p.add_argument('--phase',choices=['A','B'],default='A')
    p.add_argument('--arms',nargs='+',choices=list(ARMS)+['mahrl_raw','park_raw'],default=list(ARMS))
    p.add_argument('--subset',default='balanced')
    p.add_argument('--hours',type=int,default=168)
    p.add_argument('--workers',type=int,default=14)
    p.add_argument('--rotate',action='store_true')
    args=p.parse_args()
    base=HERE/'runs'/args.folder
    base.mkdir(parents=True,exist_ok=True)
    paths=plans(args.subset)
    tasks=[(args.phase,base,r,k,args.hours,i) for r in paths.itertuples(index=False,name='PathRow') for k in args.arms for i in (range(4) if args.rotate else [-1])]
    from types import SimpleNamespace
    tasks=[(a,b,SimpleNamespace(**r._asdict()),*tail) for a,b,r,*tail in tasks]
    write(base/f'design_{os.getpid()}.json',dict(args=vars(args),grid=GRID,public=CONFIG,rules=v.CONFIG,base=v.CFG,pricing=v.PRICES,
        paths=paths.to_dict('records'),files={f.name:digest(f) for f in HERE.glob('*.py')}))
    print('tasks',len(tasks))
    errors=0
    with ProcessPoolExecutor(max_workers=min(args.workers,len(tasks)),mp_context=mp.get_context('fork')) as pool:
        for j,f in enumerate(as_completed([pool.submit(execution,t) for t in tasks])):
            try:print(j+1,f.result(),flush=True)
            except Exception:
                errors+=1
                if errors<=2:traceback.print_exc()
    if errors:raise RuntimeError(f'{errors} failed paths')
if __name__=='__main__':main()
