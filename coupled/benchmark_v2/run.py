"""Run the paired, fully online experiments. One directory per independent path."""
import json,time,sys,hashlib,os,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
from steps import run
from account import account
from planner import ROOT,C,np
import pandas as pd
from itertools import product
import shutil
def paths():
    for ds,offsets in C['windows'].items():
        for offset,k,m in product(offsets,C['seeds'],C['methods']):yield (ds,offset,k,m)
def ident(task):
    ds,off,k,m=task
    return dict(dataset=ds,offset=off,seed=k,method=m)
def folder(root,t):
    ds,off,k,m=t
    return root/f'{ds}_{off}'/str(k)/m
def checksum(task):
    h=hashlib.sha256()
    paths=[ROOT/s for s in ('planner.py','execute.py','steps.py','account.py','run.py','gridbench.py','config.json','inputs/windows.csv','../arena_time/aemo_5min.csv','../configs/model.json','../configs/ieee33.json')]
    paths+=sorted((ROOT/'legacy').glob('*.py'))+[ROOT/'legacy/admm.cpp']+sorted((ROOT/'configs').glob('*.json'))
    paths+=[ROOT/'inputs'/('%s_%s_%s.parquet'%task[:3])]
    for path in paths:h.update(path.read_bytes())
    return h.hexdigest()
def one(root,task,N):
    f=folder(root,task)
    f.mkdir(exist_ok=True,parents=True)
    sig=checksum(task)
    if (f/'done.json').exists():
        old=json.loads((f/'done.json').read_text())
        if old['hash']!=sig or old['rounds']!=N:raise RuntimeError('Changed experiment; use a fresh output folder')
        return old
    start=time.perf_counter()
    hw,g,j,r=run(*task,N)
    mr,sc,meter=account(hw,g,j,r,ident(task))
    j['owner']+=1;j['executor']+=1
    j.to_parquet(f/'jobs.parquet',index=False)
    mr.to_csv(f/'rounds.csv',index=False)
    sc.to_csv(f/'centers.csv',index=False)
    np.savez_compressed(f/'meter.npz',**meter)
    plan_keys=[k for k in r[0] if k not in ('hist','inner_trace')]
    np.savez_compressed(f/'plans.npz',**{k:np.stack([a[k] for a in r]) for k in plan_keys})
    itr={}
    for k in ('hist','inner_trace'):
        itr[k]=np.vstack([np.column_stack((np.full(len(a[k]),i+1),a[k])) for i,a in enumerate(r)])
    assert sum(a['inner'] for a in r)==len(itr['inner_trace'])
    np.savez_compressed(f/'iterations.npz',**itr)
    result=dict(**ident(task),rounds=N,converged=int(mr.converged.sum()),outer=len(itr['hist']),inner=len(itr['inner_trace']),
           orders=int(mr.arrivals.sum()),trades=int(mr.trades.sum()),profit=mr.profit.sum()/4,seconds=time.perf_counter()-start,
           idle=hw[0].tolist(),beta=hw[1].tolist(),cap=hw[2].tolist(),grid=g.spec,hash=sig)
    (f/'done.tmp').write_text(json.dumps(result,indent=2))
    (f/'done.tmp').replace(f/'done.json')
    return result

def batch(smoke,root):
    all_tasks=[t for t in paths() if not smoke or t[2]==101]
    N=12 if smoke else C['hours']
    failures=[]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('WORKERS',12))) as pool:
        jobs={pool.submit(one,root,t,N):t for t in all_tasks}
        for idx,res in enumerate(as_completed(jobs)):
            t=jobs[res]
            try:
                d=res.result()
                print(idx+1,t,d['converged'],d['trades'],round(d['profit'],2),round(d['seconds'],1),flush=True)
            except Exception:
                folder(root,t).mkdir(exist_ok=True,parents=True)
                (folder(root,t)/f'failed_{time.time_ns()}.txt').write_text(traceback.format_exc())
                traceback.print_exc();failures.append(t)
    if failures:raise RuntimeError(failures)
if __name__=='__main__':
    smoke=sys.argv[1]=='smoke'
    assert sys.argv[1] in ('runs','smoke')
    batch(smoke,ROOT/(sys.argv[2] if len(sys.argv)>2 else sys.argv[1]))
