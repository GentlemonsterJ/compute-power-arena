"""Multi-process training. No held-out test call during checkpoint selection."""
import argparse, json, time, sys, os, traceback, math
from pathlib import Path
from dataclasses import asdict
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor,as_completed
from types import SimpleNamespace
import torch, pandas as pd, numpy as np
from .. import runner as r
from ..opponent import Settings
from .history_ext import BASE, SPEC, inputs, training_hw

def safe(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False))
    tmp.replace(path)

def table(path,records):
    tmp=path.with_suffix('.tmp')
    pd.DataFrame(records).to_csv(tmp,index=False)
    tmp.replace(path)

def snapshot(dest,models):
    dest.mkdir(exist_ok=True,parents=True)
    result={}
    for n,model in enumerate(models,1):
        f=dest/f'dc{n}.pt'
        model.save(f.with_suffix('.tmp'))
        f.with_suffix('.tmp').replace(f)
        result[f.name]=r.digest(f)
    return result

def passes_training_budget(ep,best_ep,spec):
    return ep>=spec['max_episodes'] or (ep>=spec['min_episodes'] and ep-best_ep>=spec['every']*spec['patience_validations'])

def compact_log(dest,rec):
    with (dest/'progress.jsonl').open('a') as f:
        f.write(json.dumps(rec,allow_nan=False)+'\n')
    safe(dest/'progress.json',rec)

def train(arg):
    ds,seed,kind,root,spec=arg
    sub=Path(kind)/'fit'/ds/str(seed)
    dest=root/sub
    dest.mkdir(exist_ok=True,parents=True)
    try:
        return fit(ds,seed,kind,root,spec,sub,dest)
    except Exception:
        (dest/'failure.log').write_text(traceback.format_exc())
        raise

def fit(ds,seed,kind,root,spec,sub,dest):
    base=dict(dataset=ds,seed=seed,arm=kind)
    start=time.monotonic()
    meta=dest/'trained.json'
    checksum=r.digest(root/'protocol.json')
    if meta.exists():
        m=json.loads(meta.read_text())
        assert m['protocol_sha256']==checksum
        for k,v in m['hashes'].items():assert r.digest(dest/k)==v
        return base
    htr,ctr=training_hw(ds)
    hv,cv=r.history.hardware(ds,'validation')
    val=seed+999983
    vx,vh,voff=r.history.inputs(ds,'validation',val)
    snap=dest/'resume.pt'
    state=dict(completed=0,best_score=-math.inf,best_episode=0,elapsed=0.,records=[],best_hashes={},protocol_sha256=checksum)
    if snap.exists():
        # Our own local resumable checkpoint includes optimizer states and replay buffers.
        state=torch.load(snap,map_location='cpu',weights_only=False)
        assert state['protocol_sha256']==checksum
        models=state.pop('models')
        torch.set_rng_state(state.pop('torch_state'))
        for k in state['best_hashes']:
            (dest/k).write_bytes(state['backup'][k])
            assert r.digest(dest/k)==state['best_hashes'][k]
    else:
        models=r.nets(kind,ds,seed)
    frozen_draws=[deepcopy(z.eval_rng.bit_generator.state) for z in r.nets(kind,ds,seed)] if kind=='nfsp' else []
    log=state['records']
    fast=False
    for ep in range(state['completed']+1,spec['max_episodes']+1):
        # Optional equivalent calendar can be enabled only after a separate identity check.
        if not fast and (root/'calendar_verified.json').exists():
            from . import fast_calendar
            check=json.loads((root/'calendar_verified.json').read_text())
            assert check['source_sha256']==r.digest(Path(fast_calendar.__file__)) and check['exact']
            fast_calendar.install()
            fast=True
        tic=time.monotonic()
        check_eval=ep%spec['every']==0
        for phase in (['train','validation'] if check_eval else ['train']):
            if phase=='train':
                sample=seed+(ep-1)*r.C['training_seed_stride']
                x,hours,off=inputs(ds,sample)
                hw,cpu=htr,ctr
            else:
                sample=val
                x,hours,off=vx,vh,voff
                hw,cpu=hv,cv
                for net,draw in zip(models,frozen_draws):net.eval_rng.bit_generator.state=deepcopy(draw)
            y,audit,meters,stats=r.play(ds,off,sample,kind,models,x,hours,hw,cpu,phase)
            m,dc=r.metrics(y,dict(window=phase,seed=seed,layout='past',arm=kind),hours,audit,meters)
            assert audit['verified'] and audit['reward_error']<1e-7
            assert len(dc)==4 and all(math.isfinite(c['public_margin']) for c in dc)
            for i,c in enumerate(dc):
                log.append(dict(**c,episode=ep,sample_seed=sample,dataset=ds,**stats[i],
                    audit_error=audit['reward_error'],verified=True))
            score=float(np.mean([c['public_margin'] for c in dc]))
            if phase=='train':
                train_score=score
                bids=int(m['public_bids'])
            else:
                assert all(not z for z in stats)
                if score>state['best_score']:
                    state.update(best_score=score,best_episode=ep,best_hashes=snapshot(dest,models))
                    safe(dest/'best.json',dict(**base,episode=ep,score=score,hashes=state['best_hashes']))
                if ep==spec['every']:
                    first=root/'epoch010'/sub
                    hashes=snapshot(first,models)
                    safe(first/'trained.json',dict(**base,episodes=ep,best_episode=ep,hashes=hashes,protocol_sha256=checksum))
            del y
        elapsed=state['elapsed']+time.monotonic()-start
        state['completed']=ep
        compact_log(dest,dict(**base,episode=ep,train_margin=train_score,public_bids=bids,
            validation_margin=score if check_eval else None,best_episode=state['best_episode'],
            seconds=round(elapsed,3),wall_s=round(time.monotonic()-tic,3),fast_calendar=fast))
        if check_eval:
            table(dest/'learning.csv',log)
            done=passes_training_budget(ep,state['best_episode'],spec)
            print(ds,seed,kind,ep,'validation',round(score,3),'best',state['best_episode'],'wall',round(elapsed,1), flush=True)
            if done:break
            if ep%spec['rollback_interval']==0 or ep==spec['every']:
                # Best weights and optimizer state are committed together by atomic rename.
                state['backup']={k:(dest/k).read_bytes() for k in state['best_hashes']}
                torch.save(dict(**{**state,'elapsed':elapsed},models=models,torch_state=torch.get_rng_state()),dest/'resume.tmp',pickle_protocol=5)
                (dest/'resume.tmp').replace(snap)
    last=root/'last'/sub
    hashes=snapshot(last,models)
    safe(last/'trained.json',dict(**base,episodes=ep,best_episode=ep,hashes=hashes,protocol_sha256=checksum))
    for k,v in state['best_hashes'].items():assert r.digest(dest/k)==v
    safe(meta,dict(**base,episodes=ep,best_episode=state['best_episode'],best_validation=state['best_score'],
        last_validation=score,hashes=state['best_hashes'],seconds=elapsed,protocol_sha256=checksum,
        stop='cap' if ep>=spec['max_episodes'] else 'patience',spec=spec))
    if snap.exists():snap.unlink()
    return base

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--workers',type=int,default=30)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    root=a.root.resolve()
    root.mkdir(exist_ok=True,parents=True)
    assert root!=r.HERE/'results'
    torch.set_num_threads(1)
    spec=deepcopy(SPEC)
    if a.smoke:spec.update(min_episodes=1,max_episodes=1,every=1,seeds=[101],rollback_interval=1)
    config=dict(**spec,model={k:v for k,v in r.C.items() if k not in ('episodes','validation_at','model_selection')},
        d3qn=asdict(Settings()),smoke=a.smoke,source={f.name:r.digest(f) for f in
        [r.HERE/file for file in ['opponent.py','runner.py','policy.py','mahrl.py','history.py','config.json','evaluation_plan.csv']]+[BASE/'history_ext.py']})
    if (root/'protocol.json').exists():assert json.loads((root/'protocol.json').read_text())==config
    else:safe(root/'protocol.json',config)
    tasks=[(ds,seed,kind,root,spec) for kind in spec['methods'] for ds in spec['prefix_hours'] for seed in spec['seeds']]
    # Read immutable source data once before the process fork.
    for ds in spec['prefix_hours']:r.history._past(ds)
    with ProcessPoolExecutor(min(a.workers,len(tasks))) as pool:
        fs=[pool.submit(train,t) for t in tasks]
        for f in as_completed(fs):print('done',f.result(),flush=True)
    print('PASS',len(tasks),'training groups')
if __name__=='__main__':main()
