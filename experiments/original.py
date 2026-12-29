"""Independent execution of upstream heuristic and notebook measurements."""
import argparse, contextlib, gzip, json, os, sys, multiprocessing as mp
from pathlib import Path
from functools import cache
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / 'original/gitlab'
OUT = ROOT / 'results/original'
sys.path.insert(0, str(REPO))
from GenerateExperiments import create_instance as ci
from GenerateExperiments.experiments import Experiments, HeuristicRunner
from GenerateVisualisation.experiments_analysis import Analysis
from RenewableData import renewable as re

ORDER = [0,8,4,2,1,12,10,9,6,5,3,14,13,11,7,15]
EQUAL = [0,8,12,14,15]
METRICS = ['Tasks','Services','Service','Before Due','Slowdown','Benefits','Energy Wasted','Ratio']
CITIES = ['Canberra','Dubai','Paris','Sao_Paulo']

@cache
def production(table, strategy):
    central = strategy.startswith('central')
    if table == 5:
        return re.renewable_production_bell(cDC=[16] if central else [4]*4)
    if table == 6:
        return re.renewable_production_syntactic()
    return re.renewable_production_real_norm_total(
        localdir=str(REPO/'RenewableData')+'/', total_energy=55296,
        cities=[strategy[8:]] if central else CITIES)

def measure(data, table, size, strategy, seed):
    d = data[0]
    n = len(d['dc'])
    an = Analysis('', [], [], n)
    load, due, _, _, demand, served, due_n, *_ = an.get_load_finished(size,data)
    _, jobs, _, services = an.get_workload_bidded(size,data)
    slow = an.get_slowdown(size,data)
    assert sum(jobs) <= len(d['jobs']) and sum(services) <= len(d['services'])
    money, used, avail = [], [], []
    for dc in d['dc']:
        money.append(sum(s['money']-s['penalty'] for c in dc['cores'] for s in c['scheduling']))
        used.append(sum(dc['Energy_use']))
        avail.append(sum(dc['Energy_available']))
        assert np.all(np.array(dc['Energy_use']) <= np.array(dc['Energy_available'])+1e-6)
    assert abs(sum(money)-d['Benefits']) < .1
    rows = []
    for i in range(n+1):
        def get(x):
            return sum(x) if i==n else x[i]
        def pct(x,y):
            return 100*get(x)/get(y) if get(y) else 0
        sd = sum(slow,[]) if i==n else slow[i]
        v = [100*get(jobs)/len(d['jobs']),100*get(services)/len(d['services']),
             pct(served,demand),pct(due,load),np.mean(sd) if sd else 1,
             get(money),100-pct(used,avail),get(money)/get(avail)]
        rows.append(dict(table=table,size=size,scenario=strategy,seed=seed,
                         scope='system' if i==n else f'DC{i}',before_due_count=pct(due_n,jobs),
                         **dict(zip(METRICS,v))))
    return rows

def execute(arg):
    t,size,s,seed,save = arg
    central = s.startswith('central')
    agg = 0 if central or s=='coop' else list(map(int,s))
    with open(os.devnull,'w') as sink, contextlib.redirect_stdout(sink):
        ins = getattr(ci, f'create_{size}_instance')(seed=seed, renew=production(t,s))
        exp = Experiments(ins, phase=[True], pow_variable=[.6],
                          cDC=[[16] if central else [4]*4],do_save=False,
                          runner=HeuristicRunner,runner_arg={'aggressivity':agg},
                          seed=seed if t==5 or central else 42)
        exp.start()
    if save:
        path=OUT/'runs'/f't{t}_{size}_{s}_{seed}.json.gz'
        with gzip.open(path,'wt', compresslevel=2) as f:
            json.dump(exp.storage,f)
    return measure(exp.storage,t,size,s,seed)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=24)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--save-all',action='store_true')
    args=p.parse_args()
    (OUT/'runs').mkdir(exist_ok=True,parents=True)
    with mp.get_context('fork').Pool(args.workers) as pool:
        for size in (['medium'] if args.smoke else ['medium','small','large']):
            for t in [5,6,7]:
                configs=[f'{x:04b}' if x else 'coop' for x in (EQUAL if t==5 else ORDER)]
                if t==5: configs+=['central']
                if t==7: configs+=['central_'+c for c in CITIES]
                tasks=[(t,size,s,seed,args.save_all or seed==3) for s in configs
                       for seed in ([3] if args.smoke else range(3,103))]
                d=pd.DataFrame(row for rows in pool.imap(execute,tasks) for row in rows)
                d.to_csv(OUT/(('smoke_' if args.smoke else '')+f't{t}_{size}.csv'),index=False)
                print(t,size,len(tasks),d.query('scope==@scope',local_dict={'scope':'DC0' if t==5 else 'system'}).groupby('scenario')[METRICS].mean().round(3).to_string(),flush=True)
if __name__=='__main__': main()
