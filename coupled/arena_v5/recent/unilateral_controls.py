"""Isolate each pricing component while a single seller deviates from 25% markup."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from arena_v4.run import dump,digest
from ..analyze import W
from .run import run
from .report import summarize,run_stats

# Each alternative changes only the target's quote module.
CONTROL=dict(fp='solo_fp',ewa='uniform',park='park_idle')
VALS=['profit','sold','electricity','fines','sell_n','other_profit']

def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--workers',type=int,default=20)
    args=p.parse_args()
    root=args.root
    out=root/'single_controls'
    out.mkdir()
    cfg=json.loads((root/'main/configs.json').read_text())
    params=json.loads((root/'main/parameters.json').read_text())
    variants={}
    for arm,control in CONTROL.items():
        for dc in range(1,5):
            name=f'{control}_dc{dc}'
            variants[name]=dict(cfg[f'{arm}_dc{dc}'],arm=name,policies=[control if dc==i+1 else 'markup' for i in range(4)])
    dump(out/'configs.json',variants)
    dump(out/'parameters.json',params)
    c=cfg['markup']
    todo=[(d,o,s,variants,out,params,False) for d,offs in c['windows'].items() for o in offs for s in c['seeds']]
    with ProcessPoolExecutor(args.workers) as pool:
        for part,t,_ in pool.map(run,todo):
            print(part,t,flush=True)
    main=pd.read_csv(root/'tables/center_seeds.csv').set_index(['window','seed','arm','dc']).sort_index()
    deltas=[]
    for d,o,seed,*_ in todo:
        path=out/f'{d}_{o}'/str(seed)
        frozen=pd.read_parquet(root/'main'/f'{d}_{o}'/str(seed)/'markup/jobs.parquet').sort_values('job_id').reset_index(drop=True)
        for a,control in CONTROL.items():
            for dc in range(1,5):
                name=f'{control}_dc{dc}'
                trial=path/name
                info=json.loads((trial/'verified.json').read_text())
                assert variants[name]['policies']==info['policies']
                for k,h in info['trace_hashes'].items():assert digest(trial/k)==h
                _,centers,f=run_stats(trial,dict(window=W[o],seed=seed,arm=name),c['hours'])
                pd.testing.assert_frame_equal(frozen[f.columns],f,check_exact=True)
                actual=main.loc[(W[o],seed,f'{a}_dc{dc}')]
                focal=centers[dc-1]
                diff={k:actual.loc[dc,k]-focal[k] for k in VALS[:-1]}
                diff['other_profit']=actual.profit.sum()-sum(r['profit'] for r in centers)-diff['profit']
                deltas.append(dict(window=W[o],method=a,control=control,dc=dc,seed=seed,
                                   target=actual.loc[dc,'profit'],reference=focal['profit'],**diff))
    u=pd.DataFrame(deltas)
    u.to_csv(out/'individual.csv',index=False)
    byseed=u.groupby(['window','method','seed'])[VALS].mean().reset_index()
    bydataset=byseed.assign(dataset=byseed.window.str.split().str[0]).groupby(['dataset','method','seed'])[VALS].mean().reset_index()
    summary=summarize(bydataset,['dataset','method'],VALS,True)
    summary.to_csv(out/'datasets.csv',index=False)
    summarize(byseed,['window','method'],VALS,True).to_csv(out/'windows.csv',index=False)
    summarize(u,['window','method','dc'],VALS,True).to_csv(out/'sites.csv',index=False)
    print('PASS',len(u),'single-center controls')
    print(summary[['dataset','method','profit','profit_lo','profit_hi','sell_n']].round(4).to_string(index=False))

if __name__=='__main__':
    main()
