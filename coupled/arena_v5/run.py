"""Run V5 paired D windows. Always allocate new output paths."""
import argparse,json,sys,time,hashlib,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from copy import deepcopy
import numpy as np
import pandas as pd
from arena_v4.inputs import hardware,cpu_capacity
from arena_v4.run import dump,digest
from .engine import Engine
from .history import prepare,apply
from .verify import verify
from .stages import stages,ROOT
from .policies import Rule

def frame_for(data,c):
    x=apply(data,c)
    live=x.arrival>=0
    if c['hours']!=168: x=x[x.arrival<c['hours']].copy()
    for name in ['delay_penalty_rate','termination_penalty']:
        x.loc[x.arrival>=0,name]*=c['penalty_factor']
    assert np.all(x.customer==data.loc[x.index,'customer'])
    return x

def simulate(x,ds,off,seed,c):
    hw=hardware(ds,off)
    cpu=cpu_capacity(hw[2])
    agents=[Rule(dc,c['policy'],deepcopy(c)) for dc in range(4)]
    sim=Engine(x,hw,cpu,off,seed,agents,c,c['signal'])
    y=sim.run()
    check=verify(y['jobs'],y['grid'],y['centers'],hw,cpu,c['hours'],offset=off,config=c,source=x,
                 orders=y['orders'],bids=y['bids'],ledger_events=y['ledger'])
    flow=y['flow']
    np.testing.assert_allclose(flow.opening+flow.arrivals+flow.imported-flow.exported-flow.settled,flow.closing,atol=1e-6)
    assert flow.groupby('dc').closing.last().abs().max()<1e-6
    assert np.isclose(flow.arrivals.sum(),(x.est*x.gpu_count).sum())
    assert np.isclose(flow.imported.sum(),flow.exported.sum())
    return y,check

def match_v4(tables,ds,off,seed):
    old=ROOT.parent/'arena_v4'/'firm_runs'/f'{ds}_{off}'/str(seed)/'market'
    for k,df in tables.items():
        ref=pd.read_parquet(old/(k+'.parquet'))
        pd.testing.assert_frame_equal(df[ref.columns],ref,check_exact=True,check_dtype=False)

def worker(args):
    ds,off,seed,names,small,folder=args
    data=prepare(ds,off,seed)
    cs=stages()
    result=[]
    for name in names:
        c=cs[name]
        if small:c.update(hours=8)
        dest=folder/f'{ds}_{off}'/str(seed)/name
        dest.mkdir(parents=True,exist_ok=False)
        tic=time.monotonic()
        try:
            x=frame_for(data,c)
            y,check=simulate(x,ds,off,seed,c)
            if not small and name=='baseline':match_v4(y,ds,off,seed)
            for k,df in y.items():df.to_parquet(dest/f'{k}.parquet',compression='zstd',index=False)
            check.update(arm=name,ds=ds,offset=off,seed=seed,baseline_exact=name=='baseline' and not small,
                         seconds=time.monotonic()-tic,inputs=x.attrs,hashes={p.name:digest(p) for p in dest.glob('*.parquet')})
            dump(dest/'verified.json',check)
            result.append((name,check['verified_trades'],round(check['seconds'],2)))
        except Exception:
            (dest/'failure.log').write_text(traceback.format_exc())
            result.append((name,'FAIL',str(dest)))
    return ds,off,seed,result

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--workers',type=int,default=16)
    ap.add_argument('--arms',nargs='+')
    args=ap.parse_args()
    cs=stages()
    arms=args.arms or list(cs)
    cfg={k:cs[k] for k in arms}
    base=cs['baseline']
    if args.smoke:
        for c in cfg.values():c.update(hours=8,seeds=[101])
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    dump(out/'configs.json',cfg)
    files=[*ROOT.glob('*.py'),*ROOT.glob('*.json'),*ROOT.parent.glob('arena_v4/*.py'),*ROOT.parent.glob('benchmark_v2/configs/*.json'), ROOT.parent/'arena_time/aemo_5min.csv',ROOT.parent/'benchmark_v2/gridbench.py']
    dump(out/'manifest.json',dict(python=sys.version,pandas=pd.__version__,numpy=np.__version__,
         sha256={str(x.relative_to(ROOT.parent)):digest(x) for x in files}))
    todo=[(d,o,s,arms,args.smoke,out) for d,offs in base['windows'].items() for o in offs
          for s in ([101] if args.smoke else base['seeds'])]
    errors=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed(pool.submit(worker,t) for t in todo):
            d,o,s,stats=future.result()
            print(d,o,s,stats,flush=True)
            errors.extend(z for z in stats if z[1]=='FAIL')
    if errors:raise ValueError(errors)
    print('PASS',len(todo)*len(arms),'paths',flush=True)
if __name__=='__main__':main()
