from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import time,sys,json,os,gzip,hashlib,traceback,shutil,math
import numpy as np,pandas as pd
from scenarios import PROTO,ROOT,scenario
from environment import Arena
def jsonable(v):
    if isinstance(v,dict):return {str(k):jsonable(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [jsonable(x) for x in v]
    if isinstance(v,np.ndarray):return jsonable(v.tolist())
    if isinstance(v,np.generic):return jsonable(v.item())
    if isinstance(v,float) and not math.isfinite(v):return None
    return v
def save(p,v):
    p.write_text(json.dumps(jsonable(v),ensure_ascii=False,indent=1))
def digest(v):return hashlib.sha256(repr(v).encode()).hexdigest()
def taskpath(tag,d,o,k):return ROOT/tag.split('_')[0]/'runs'/tag/f'{d}_{o}'/str(k)
def execute(args):
    tag,cfg,d,o,k,smoke=args
    t0=time.time()
    p=taskpath(tag,d,o,k)
    if smoke:p=ROOT/tag.split('_')[0]/'smoke'/tag/d
    if (p/'ok.json').exists() and not smoke:
        if json.loads((p/'ok.json').read_text())['cfg']!=cfg:raise ValueError(('Refuse stale',p))
        return str(p)+' cached'
    p.mkdir(parents=True,exist_ok=True)
    try:
        s=scenario(cfg,d,o,k)
        if smoke:
            s.jobs=tuple([q for q in s.jobs if q.arrival<s.w][-5:]+[q for q in s.jobs if q.arrival>=s.w][:18])
        engine=Arena
        if tag.startswith('Diagnostic_') and cfg.get('diagnostic'):
            from diagnose import Diagnostic
            engine=Diagnostic
        a=engine(s,cfg.get('policy','adaptive'),rules=s.rules,detail=False)
        a.capture6=tag.startswith("V6_")
        y,c,j,h=a.run()
        assert np.allclose(j.service,j.success*j.committed_hours*j.locked_price)
        assert np.allclose(j.fine,np.where(j.success,np.maximum(0,j.delivered-j.due)*j.delay_penalty_rate,j.termination_penalty))
        assert np.all(j.termination_penalty+1e-8>=j.delay_penalty_rate*(j.hard-j.due))
        assert not (j.duplicated('job_id')).any()
        sub=j[j.arrival>=s.w]
        assert len(sub)>0
        assert np.isclose(j.worked_h.sum(),h['busy'].sum())
        j.to_parquet(p/'jobs.parquet',index=False)
        pd.DataFrame(a.changes,columns=['job_id','dc','time','old','new','reason','event','expected_saving']).to_parquet(p/'changes.parquet',index=False)
        np.savez_compressed(p/'grid.npz',**h,limits=a.power.limits)
        with gzip.open(p/'rounds.jsonl.gz','wt',compresslevel=2) as f:
            for row in a.rounds:
                for x in row.get("decisions",{}).values():x.pop('joint',None)
                f.write(json.dumps(jsonable(row),separators=(',',':'))+'\n')
        meta=dict(tag=tag,dataset=d,offset=o,seed=k,w=s.w,end=s.end,T=s.T,start=s.offset,
            idle=s.idle,beta=s.beta,cap=s.cap,normal_cap=getattr(s,"normal_cap",s.cap),params=s.rules,cfg=cfg,inputs=s.meta['sha256'],
            order_hash=digest(list(zip(sub.job_id,sub.arrival-s.w,sub.actual))),owner_hash=digest(sub.owner.tolist()),
            contract_hash=digest(list(zip(sub.customer,sub.due-s.w,sub.hard-s.w))),runtime_s=time.time()-t0)
        save(p/'ok.json',meta)
        return f"{tag} {d} {o} {k}: {len(sub)} orders, {sub.outsourced.sum()} trades, {time.time()-t0:.1f}s"
    except Exception:
        stamp=time.time_ns()
        (p/f'failure_{stamp}.txt').write_text(traceback.format_exc())
        raise
def run(stage,mode='both'):
    folder=ROOT/stage
    cfgs=json.loads((folder/'config.json').read_text())
    jobs=[(tag,c,d,o,k,False) for tag,c in cfgs.items() for d,offsets in PROTO['offsets'].items() for o in offsets for k in PROTO['seeds']]
    if mode!='full':
        smoke=[(*j[:-1],True) for j in jobs if j[3]==PROTO['offsets'][j[2]][0] and j[4]==101]
        with ProcessPoolExecutor(min(12,len(smoke))) as pool:
            for msg in pool.map(execute,smoke): print("SMOKE",msg,flush=True)
        (folder/'smoke.ok').write_text(digest(cfgs))
    if mode=='smoke':return
    assert (folder/'smoke.ok').read_text()==digest(cfgs)
    failed=[]
    with ProcessPoolExecutor(int(os.environ.get('WORKERS',PROTO['workers']))) as pool:
        fut={pool.submit(execute,t):t for t in jobs}
        for j in as_completed(fut):
            try: print(j.result(),flush=True)
            except Exception as e: print(fut[j],e,flush=True);failed.append(fut[j])
    if failed:raise ValueError(f'{len(failed)} failed')
if __name__=='__main__':run(*sys.argv[1:])
