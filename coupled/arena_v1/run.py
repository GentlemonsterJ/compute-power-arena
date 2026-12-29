"""Reproducible scenario matrix. Run in the coupled directory, see run.sh."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from itertools import product
from dataclasses import asdict
import hashlib,gzip,time,json,sys
import pandas as pd
import numpy as np
from planning import HERE,RULES
from environment import Arena
from stream import load

OUT=HERE/'outputs'
CFG=RULES["real"]
CASES={"adaptive":"adaptive","fixed_belief":"fixed","history":"history","cost":"cost",
       "markup":"markup","ewa":"ewa","no_opponent":"no_opponent","no_cf":"no_cf",
       "no_trade":"local","no_grid_feedback":"adaptive","opf":"adaptive","flat":"adaptive"}
for _i in range(4):
    CASES["rotate"+str(_i+1)]=["adaptive" if k==_i else "markup" for k in range(4)]


def tasks():
    all_runs=[]
    for d in CFG["datasets"]:
        window=CFG["hours"] if d=="kestrel" else 2*CFG["hours"]
        for case,seed in product(CASES,CFG["seeds"]):
            all_runs.append((d,window,seed,case))
    all_runs.extend(("alibaba",CFG["hours"],seed,"adaptive") for seed in CFG["seeds"])
    return all_runs


def folder(task):
    d,window,seed,case=task
    return OUT/"runs"/f"{d}_{window}h"/str(seed)/case


def serializable(x):
    if isinstance(x,dict):return {str(k):serializable(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [serializable(v) for v in x]
    if isinstance(x,np.ndarray):return serializable(x.tolist())
    if isinstance(x,np.generic):return serializable(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    return x


def write_json(path,value):
    path.write_text(json.dumps(serializable(value),ensure_ascii=False,indent=2,allow_nan=False))


def run(task):
    d,w,seed,case=task
    p=folder(task)
    p.mkdir(parents=True,exist_ok=True)
    mode={"no_grid_feedback":"fixed","opf":"opf","flat":"flat"}.get(case,"hybrid")
    tick=time.monotonic()
    s=load(d,seed,w,CFG["offset"],CFG["tail"])
    sample=(seed==CFG["seeds"][0] and case=="adaptive")
    a=Arena(s,CASES[case],mode,detail=sample)
    summary,c,j,h=a.run()
    fingerprint=hashlib.sha256(repr(s.jobs).encode()).hexdigest()
    key=dict(dataset=d,hours=w,seed=seed,case=case,pricing=mode,order_hash=fingerprint)
    meta=dict(**key,**summary,changes=len(a.changes),slips=int(j.promise_slip.sum()),
              decision_seconds=c.decision_seconds.sum(),elapsed=time.monotonic()-tick)
    write_json(p/'meta.json',dict(run=meta,source=s.meta,policies=CASES[case]))
    c.to_csv(p/'centers.csv',index=False)
    j.to_parquet(p/'jobs.parquet',index=False)
    pd.DataFrame(a.hour_log).to_csv(p/'earnings.csv',index=False)
    pd.DataFrame(a.changes,columns=['job_id','dc','time','old','new','reason','event','expected_saving']).to_csv(p/'replans.csv',index=False)
    np.savez_compressed(p/'grid.npz',**h)
    with gzip.open(p/'rounds.jsonl.gz','wt') as log:
        for row in a.rounds: print(json.dumps(serializable(row),allow_nan=False),file=log)
    if sample and a.trace:
        k=a.trace["request"]["id"]
        a.trace["settlement"]=j.loc[j.job_id==k].iloc[0].to_dict()
        a.trace["revision_history"]=[row for row in a.changes if row["job_id"]==k]
        write_json(p/'order_trace.json',a.trace)
    return (task,len(j),summary['asked'],summary['wins'],round(meta["elapsed"],1))


if __name__=='__main__':
    all_tasks=tasks()
    if 'quick' in sys.argv:
        all_tasks=[k for k in all_tasks if k[-1]=='adaptive' and k[2]==101]
    if 'resume' in sys.argv:
        all_tasks=[k for k in all_tasks if not (folder(k)/'rounds.jsonl.gz').exists()]
    with ProcessPoolExecutor(max_workers=CFG["workers"]) as pool:
        pending={pool.submit(run,k):k for k in all_tasks}
        for idx,f in enumerate(as_completed(pending)):
            print(idx+1,len(pending),f.result(),flush=True)
