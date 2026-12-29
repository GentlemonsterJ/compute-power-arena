"""Isolate depth of queue search from a change to its other decision rules."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd
from arena_v4.run import dump, digest
from . import run

def experiment(task):
    # This worker is a dedicated diagnostic process. No changes to any source config.
    run.CONFIG=dict(run.CONFIG,batch_limit=1)
    return run.one(*task)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=6)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    jobs=[(d,o,s,k,'markup',a.out,168) for d,offs in run.CFG['windows'].items()
          for o in offs for s in run.CFG['seeds'] for k in ['batch','full']]
    dump(a.out/'config.json',dict(runtime=dict(run.CONFIG,batch_limit=1),base=run.CFG,prices=run.PRICES,
        stages=['batch','full'],seeds=run.CFG['seeds'],arms=['markup'],
        sha256={str(p.relative_to(run.ROOT.parent)):digest(p) for p in
                [run.HERE/f for f in ['run.py','config.json','batch.py','rights.py','single_edit.py']]}))
    with ProcessPoolExecutor(a.workers) as pool:
        pairs=list(pool.map(experiment,jobs))
    market=pd.DataFrame([m for m,_ in pairs])
    assert len(market)==40 and market.batch_multi.sum()==0
    market.to_csv(a.out/'market_seeds.csv',index=False)
    pd.DataFrame([z for _,cs in pairs for z in cs]).to_csv(a.out/'center_seeds.csv',index=False)
    print('PASS',len(pairs),'one-edit reference paths')
if __name__=='__main__':
    main()
