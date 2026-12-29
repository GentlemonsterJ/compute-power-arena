"""Reproduce the full paired experiment or the short preflight."""
import argparse
import json
from copy import deepcopy
from pathlib import Path
import datetime as dt
from hashlib import sha256
import os,sys,platform,time,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
from .engine import Engine,HERE,settings
from .inputs import load,hardware
from .policies import Rule
from .verify import verify

def py(x):
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x).__name__)

def dump(p,data):
    p.write_text(json.dumps(data,indent=2,ensure_ascii=False,default=py,allow_nan=False))

def digest(file):
    return sha256(file.read_bytes()).hexdigest()

def execute(f,frame,ds,off,seed,arm,c,policies=None):
    variant,signal,default=c['experiments'][arm]
    f.mkdir(exist_ok=False,parents=True)
    hw=hardware(ds,off)
    cpus=np.maximum(c['cpu_floor'],c['cpu_per_card']*hw[2])
    kinds=policies or [default]*4
    agents=[Rule(i,k,deepcopy(c)) for i,k in enumerate(kinds)]
    tic=time.perf_counter()
    a=Engine(frame,hw,cpus,off,seed,agents,c,signal)
    tables=a.run()
    path=verify(tables['jobs'],tables['grid'],tables['centers'],hw,cpus,c['hours'],
               offset=off,config=c,source=frame)
    path.update(offset=off,dataset=ds,seed=seed,arm=arm,variant=variant,signal=signal,
              policies=kinds,seconds=time.perf_counter()-tic,
              inputs=frame.attrs,capacity=hw[2].tolist(),cpu=cpus.tolist())
    if a.snapshot is not None:
        dump(f/'example.json',a.snapshot)
    for key,x in tables.items():
        x.to_parquet(f/(key+'.parquet'),index=False,compression='zstd')
    path['checksums']={p.name:digest(p) for p in f.glob('*.parquet')}
    dump(f/'verified.json',path)
    return path

def batch(one):
    dest,ds,off,seed,c,arms=one
    cached={};complete=[];failed=[]
    for arm in arms:
        var=c['experiments'][arm][0]
        f=dest/f'{ds}_{off}'/str(seed)/arm
        try:
            if var not in cached:
                df=load(ds,off,seed,var)
                cached[var]=df[(df.arrival>=-c['warm'])&(df.arrival<c['hours'])].copy()
            res=execute(f,cached[var],ds,off,seed,arm,c)
            complete.append((arm,res['verified_jobs'],res['verified_trades'],round(res['seconds'],2)))
        except Exception:
            f.mkdir(exist_ok=True,parents=True)
            (f/'failure.log').write_text(traceback.format_exc())
            failed.append(str(f))
    return (ds,off,seed),complete,failed

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--workers',type=int,default=10)
    p.add_argument('--arms',nargs='+')
    p.add_argument('--config',type=Path,default=HERE/'config.json')
    args=p.parse_args()
    c=json.loads(args.config.read_text())
    if c['review_minutes']<=0 or c['review_minutes']%15 or c['overrun_extension_h']<=0:
        raise ValueError('review intervals use positive multiples of 15min')
    if args.smoke:c.update(hours=8,seeds=[101])
    folder=args.out.resolve()
    folder.mkdir(exist_ok=False,parents=True)
    arms=args.arms or list(c['experiments'])
    dump(folder/'effective.json',c)
    watched=[*HERE.glob('*.py'),HERE/'config.json',HERE.parent/'arena_v1/market.py',
             HERE.parent/'arena_time/aemo_5min.csv',HERE.parent/'benchmark_v2/gridbench.py',
             HERE.parent/'benchmark_v2/execute.py',*list((HERE.parent/'benchmark_v2/configs').glob('*.json')),
             *list((HERE.parent/'benchmark_v2/legacy').glob('*.py'))]
    dump(folder/'manifest.json',dict(start=dt.datetime.now(dt.timezone.utc).isoformat(),
         python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__,arms=arms,
         source={str(x.relative_to(HERE.parent)):digest(x) for x in watched}))
    todo=[(folder,ds,off,s,c,arms) for ds,offs in c['windows'].items() for off in offs for s in c['seeds']]
    failures=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in as_completed([pool.submit(batch,x) for x in todo]):
            who,done,bad=result.result()
            print(who,done,bad,flush=True)
            failures+=bad
    if failures:raise RuntimeError('failed paths logged in '+str(failures))
    print('PASS',len(arms)*len(todo),'verified trajectories')
if __name__=='__main__':main()
