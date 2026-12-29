"""Pre-specified duration extension, plus post-hoc data checks. Does not mutate the main design."""
import sys,json,gzip,os
from functools import lru_cache
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
import simulate
from engine import build,ROOT,DESIGN
from scenarios import estimates
from evolve import save
from summarize import stats
OUT=ROOT/'extension'
CONTROLS={
 'd14':dict(DESIGN['arms']['v26'],hours=336),
 'd14old':dict(DESIGN['arms']['v26base'],hours=336),
 'mean':dict(DESIGN['arms']['v24'],diagnostic='mean'),
 'q95':dict(DESIGN['arms']['v24'],diagnostic='q95'),
 'joint':dict(DESIGN['arms']['v24'],diagnostic='joint')}

def alt(cfg,d,o,k):
    sim=build(cfg,d,o,k)
    opt=cfg.get('diagnostic')
    if not opt:return sim
    def change(j):
        if j.arrival<sim.w:return j
        p=estimates(d)[j.id]
        # Positive reserve remains at least the expected duration.
        if opt in ('joint','mean'):
            j=replace(j,est=p['knnmean'],reserve=max(j.reserve,p['knnmean']))
        if opt in ('joint','q95'):
            # Move both SLA boundaries together. The 72h tail is the maximum extra budget.
            uplift=max(0.,min(p['q95']-j.contract,j.arrival+72.-j.hard))
            j=replace(j,due=j.due+uplift,hard=j.hard+uplift)
        return j
    sim.jobs=tuple(change(j) for j in sim.jobs)
    return sim

def worker(args):
    tag,d,o,k,sm=args
    simulate.ROOT=OUT
    simulate.DESIGN['arms'][tag]=CONTROLS[tag]
    simulate.build=alt
    # The main runner checks unchanged 48h contract terms. This extra SLA
    # experiment checks the unchanged non-SLA fields and exact extension separately.
    if tag in ('q95','joint'):
        old=simulate.facts
        def checked(a,j,h,p,t,ds,off,seed,small):
            e=old(a,j,h,p,t,ds,off,seed,True)
            if not small:
                ref=pd.read_parquet(ROOT/'runs/v24'/f'{d}_{o}'/str(k)/'jobs.parquet')
                cols='job_id arrival actual earliest gpu owner transferable contract customer termination_penalty tier delay_penalty_rate'.split()
                pd.testing.assert_frame_equal(ref[cols],j[cols])
                assert ((j.due-ref.due)>=-1e-9).all()
                assert np.allclose(j.due-ref.due,j.hard-ref.hard)
                e['mean_extra_h']=(j.due-ref.due)[j.arrival>=24].mean()
            return e
        simulate.facts=checked
    try:return simulate.run(args)
    finally:
        if tag in ('q95','joint'):simulate.facts=old

def main(long):
    OUT.mkdir(exist_ok=True)
    save(OUT/'design.json',CONTROLS)
    arms=['d14old','d14'] if long else ['mean','q95','joint']
    # Single common initial window per dataset. A second full Kestrel fortnight
    # is outside the trace. Both A and K use the first admissible offset.
    tasks=[(a,d,o,k,False) for d,offs in DESIGN['windows'].items() for o in (offs[:1] if long else offs)
        for k in DESIGN['seeds'] for a in arms]
    with ProcessPoolExecutor(int(os.environ.get('WORKERS','12'))) as pool:
        for x in pool.map(worker,[(*j[:4],True) for j in tasks if j[3]==101 and j[2]==DESIGN['windows'][j[1]][0]]):
            print('smoke',x['arm'],x['dataset'],flush=True)
        records=[]
        for f in as_completed([pool.submit(worker,a) for a in tasks]):
            x=f.result()
            print(x['arm'],x['dataset'],x['offset'],x['seed'],round(x['seconds'],2),flush=True)
            records.append(x)
    arr=[]
    for x in records:
        p=OUT/'runs'/x['arm']/f"{x['dataset']}_{x['offset']}"/str(x['seed'])
        row,*_=stats((p,x,CONTROLS[x['arm']]))
        arr.append(row)
    df=pd.DataFrame(arr).sort_values(['arm','dataset','offset','seed'])
    tag='fortnight' if long else 'extra'
    df.to_csv(OUT/(tag+'.csv'),index=False)
    df.groupby(['arm','dataset']).mean(numeric_only=True).to_csv(OUT/(tag+'_means.csv'))
    assert len(df)==len(tasks)
if __name__=='__main__':main(sys.argv[1]=='long')
