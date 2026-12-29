"""Heterogeneous diagnostic with every rival identity under reverse Vickrey."""
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
from itertools import product
from tempfile import TemporaryDirectory
from pathlib import Path
import pandas as pd
import numpy as np
from experiments.gpu import CFG,write_jobs,write_env,simulate,location,compute
from experiments.tables import statistics,FIX

def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=24)
    workers=parser.parse_args().workers
    names=list(CFG['capacity_per_dc'])
    seeds=CFG['seeds']
    policies=[''.join(b) for b in product('01',repeat=4)]
    missing=[p for p in policies if p not in CFG['markets']]
    paired=[]
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        with ProcessPoolExecutor(min(workers,12)) as pool:
            list(pool.map(write_jobs,[(n,s,root/f'{n}-{s}',False) for n in names for s in seeds]))
        with ThreadPoolExecutor(workers) as pool:
            for name in names:
                out=location(name)
                env={'hetero':write_env(root/f'{name}-hetero',name,'hetero')}
                old=pd.read_csv(out/'events_summary.csv',dtype={'policy':str})
                tasks=[(root,name,'hetero',p,s,out,False) for s in seeds for p in missing]
                new=pd.DataFrame(x for rows in pool.map(simulate,tasks) for x in rows)
                allruns=pd.concat([old.query('case=="hetero" and policy!="coop"'),new],ignore_index=True)
                assert len(allruns)==len(seeds)*16*4
                met=compute(allruns,env)
                met.to_csv(out/'identity_metrics.csv',index=False,na_rep='N/A')
                dc=met.query('scope=="DC0"').set_index(['policy','seed'])[FIX]
                for opp in policies[:8]:
                    diff=dc.loc['1'+opp[1:]]-dc.loc[opp]
                    paired.append(diff.reset_index().assign(trace=name,opponents=opp[1:],aggressive=opp.count('1')))
                print(name,len(tasks),'additional runs',flush=True)
    summary=statistics(pd.concat(paired),['trace','aggressive','opponents'],FIX)
    summary.to_csv('tables/heterogeneous_identities.csv',index=False)
    print(summary.query('metric=="Benefits"').pivot(index='trace',columns='opponents',values='mean').round().to_string())
if __name__=='__main__': main()
