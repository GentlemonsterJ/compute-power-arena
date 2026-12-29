"""Paired trace campaigns. Run as python -m experiments.gpu."""
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from functools import cache
from pathlib import Path
import argparse, csv, gzip, io, json, subprocess, tempfile, shutil, os, time
import numpy as np
import pandas as pd
from src.data_adapter.prepare import CFG, contracts
from src.metrics.gpu import compute

FIELDS='dc submitted window last won ontime late_dead multiple zero retries revenue penalties slowdown_sum used busy window_busy wait_sum estimate_penalty'.split()
CASES=['medium','low','high','hetero','hourly','ninja']
BASE=Path('data/processed')

def location(name):
    return Path('results')/({'ali_mixed':'alibaba/mixed','seren':'acme/seren','kalos':'acme/kalos'}.get(name,name))

@cache
def shape(i):
    city=CFG['energy']['cities'][i]
    x=sum(pd.read_csv(f'original/gitlab/RenewableData/ninja_{kind}_{city}.csv',header=3).electricity.to_numpy()
          for kind in ('pv','wind'))
    return (x-x.min())/(x.max()-x.min())

def environment(name,case):
    c=CFG['energy']; h=CFG['heterogeneous']
    base=CFG['capacity_per_dc'][name]
    resource=[]; profiles=[]
    for i in range(4):
        hetero=case=='hetero'
        scale=h['capacity'][i] if hetero else CFG['pressure_capacity_factor'].get(case,1)
        reserve=h['reserved_fraction'][i] if hetero else 0
        speed=h['speed'][i] if hetero else 1
        if case in ['ninja','hetero']:
            ratio=c['trace_floor']+(1-c['trace_floor'])*shape(i)
        else:
            ratio=c['base_fraction']+c['amplitude']*np.sin(2*np.pi*(np.arange(8760)%24)/24)
        profiles.append(np.tile((c['idle_w']+c['dynamic_w'])*ratio,3))
        available=[]; installed=[]
        for k,(sku,n) in enumerate(base.items()):
            # SKU-specific provisioning for mixed Alibaba. No cross-SKU substitution.
            factor=scale
            if hetero and len(base)>1 and h['sku_rotation']:
                factor=h['capacity'][(i+k)%4]
            cards=max(1,int(n*factor+.5))
            installed.append(cards)
            available.append(max(1,int(cards*(1-reserve)+.5)))
        resource.append(dict(dc=i,installed=sum(installed),reserved=sum(installed)-sum(available),
                             free=available,speed=speed,types=list(base)))
    return resource,profiles

def write_env(path,name,case):
    resources,profiles=environment(name,case)
    step=CFG['hourly_step_s'] if case=='hourly' else 0
    with path.open('w') as file:
        print(step,CFG['retry_s'],CFG['cpu_per_gpu'],CFG['energy']['idle_w'],CFG['energy']['dynamic_w'],
              len(resources[0]['types']),len(profiles[0]),file=file)
        for row,profile in zip(resources,profiles):
            print(row['speed'],*row['free'],file=file)
            print(' '.join(map(str,profile.tolist())),file=file)
    return resources,profiles

def write_jobs(args):
    name,seed,path,smoke=args
    df=pd.read_csv(BASE/f'{name}.csv.gz',nrows=1500 if smoke else None)
    keys=list(CFG['capacity_per_dc'][name])
    df['sku']=df.gpu_type.map(keys.index)
    df['arrival_time']-=df.arrival_time.min()
    c=contracts(df,seed,CFG['contract'])
    cols='sku gpu_count cpu_count arrival_time forecast due_time deadline min_price max_price penalty penalty_max penalty_dead actual_runtime'.split()
    x=pd.concat([df,c],axis=1)[cols]
    assert x.notna().all().all()
    x.to_csv(path,index=False,header=False,sep=' ',float_format='%.16g')
    return name,seed,len(x)

def simulate(args):
    root,name,case,policy,seed,out,args_audit=args
    audit=case=='medium' and seed==CFG['seeds'][0] and args_audit
    path=root/f'{name}-{policy}.log'
    cmd=['build/market',root/f'{name}-{seed}',root/f'{name}-{case}',policy,str(seed),path if audit else '-']
    res=subprocess.run(cmd,text=True,stdout=subprocess.PIPE,check=True)
    data=[]
    for line in csv.reader(io.StringIO(res.stdout)):
        row=dict(zip(FIELDS,map(float,line),strict=True))
        row['dc']=int(row['dc'])
        data.append(dict(trace=name,case=case,policy=policy,seed=seed,**row))
    assert len(data)==4 and sum(v['won'] for v in data)<=data[0]['submitted']
    if audit:
        with path.open('rb') as f,gzip.open(out/(policy+'.log.gz'),'wb',compresslevel=2) as g:
            shutil.copyfileobj(f,g)
    return data

def main():
    p=argparse.ArgumentParser()
    p.add_argument('names',nargs='*')
    p.add_argument('--workers',type=int,default=24)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--no-audit',action='store_true')
    args=p.parse_args()
    names=args.names or list(CFG['capacity_per_dc'])
    seeds=CFG['seeds'][:1] if args.smoke else CFG['seeds']
    start=time.time()
    with tempfile.TemporaryDirectory(prefix='market-work-') as tmp:
        root=Path(tmp)
        params=[(n,s,root/f'{n}-{s}',args.smoke) for n in names for s in seeds]
        with ProcessPoolExecutor(min(args.workers,12)) as workers:
            counts=list(workers.map(write_jobs,params))
        print('Prepared',len(counts),'traces and contracts after',round(time.time()-start,1),'s',flush=True)
        with ThreadPoolExecutor(args.workers) as pool:
            for name in names:
                out=location(name)
                if args.smoke: out=out/'smoke'
                out.mkdir(exist_ok=True,parents=True)
                envs={case:write_env(root/f'{name}-{case}',name,case) for case in CASES}
                (out/'resources.json').write_text(json.dumps({k:v[0] for k,v in envs.items()},indent=2))
                tasks=[(root,name,case,pol,seed,out,not (args.smoke or args.no_audit))
                    for case in CASES for seed in seeds for pol in CFG['markets']]
                rows=pd.DataFrame(x for block in pool.map(simulate,tasks) for x in block)
                rows.to_csv(out/'events_summary.csv',index=False)
                met=compute(rows,envs)
                met.to_csv(out/'metrics.csv',index=False,na_rep='N/A')
                print(name,len(tasks),'runs after',round(time.time()-start,1),'s',flush=True)
                print(met.query('scope=="system" and case=="medium"').groupby('policy')
                    [['Tasks','Before Due','Benefits','GPU Utilization','Multi Bid']].mean().round(2).to_string(),flush=True)
if __name__=='__main__': main()
