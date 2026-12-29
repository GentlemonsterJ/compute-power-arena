"""Owner-allocation experiment. No modification of the V5 engines or archived results."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from arena_v4.inputs import hardware,cpu_capacity,MODEL
from arena_v4.run import dump,digest
from arena_v5.stages import stages, ROOT
from arena_v5.run import prepare,frame_for
from arena_v5.engine import Engine
from arena_v5.policies import Rule
from arena_v5.seller import Decline
from arena_v5.verify import verify

SCHEMES=['original','equal','iid']
ACTIONS=['risk_local','risk','dc1','dc2','dc3','dc4']

def allocation(x,ds,off,seed):
    ids=pd.read_parquet(ROOT.parent/f'arena_data_v3/data/{ds}_full.parquet',columns=['job_id']).job_id
    pos=pd.Index(ids).get_indexer(x.job_id)
    assert pos.min()>=0 and x.job_id.is_unique
    u=np.random.default_rng(seed+MODEL['owner_seed_offset']).random(len(ids))[pos]
    ref=np.searchsorted([40,70,90,100],u*100,side='right')
    np.testing.assert_array_equal(ref,x.owner)
    eq=ref.copy()
    # Within each phase assign the same U by rank. Resolve indivisible remainders independently.
    for phase,mask in enumerate([x.arrival<0,x.arrival>=0]):
        ix=np.flatnonzero(mask)
        seq=ix[np.argsort(u[ix],kind='stable')]
        counts=np.full(4,len(ix)//4)
        counts[np.random.default_rng([seed,off,phase,613]).permutation(4)[:len(ix)%4]]+=1
        eq[seq]=np.repeat(np.arange(4),counts)
        np.testing.assert_array_equal(np.bincount(eq[ix],minlength=4),counts)
    return pd.DataFrame(dict(job_id=x.job_id,arrival=x.arrival,u=u,original=ref,equal=eq,iid=(4*u).astype(int)))

def run(arg):
    ds,off,seed,scheme,small,out=arg
    cs=stages()
    if small:
        for c in cs.values():c['hours']=8
    x=frame_for(prepare(ds,off,seed),cs['risk'])
    owners=allocation(x,ds,off,seed)
    path=out/scheme/f'{ds}_{off}'/str(seed)
    path.mkdir(parents=True,exist_ok=False)
    if scheme=='original':owners.to_parquet(path/'allocations.parquet',index=False)
    source=x.copy()
    source['owner']=owners[scheme].to_numpy().astype(x.owner.dtype)
    pd.testing.assert_frame_equal(x.drop(columns='owner'),source.drop(columns='owner'),check_exact=True)
    hw=hardware(ds,off)
    cpu=cpu_capacity(hw[2])
    ref_revenue=None
    for action in ACTIONS:
        tic=time.monotonic()
        dest=path/action
        dest.mkdir()
        c=deepcopy(cs['risk_local' if action=='risk_local' else 'risk'])
        agents=[(Decline if action==f'dc{i+1}' else Rule)(i,c['policy'],deepcopy(c)) for i in range(4)]
        z=Engine(source.copy(),hw,cpu,off,seed,agents,c,c['signal']).run()
        audit=verify(z['jobs'],z['grid'],z['centers'],hw,cpu,c['hours'],offset=off,config=c,source=source,
                     orders=z['orders'],bids=z['bids'],ledger_events=z['ledger'])
        flow=z['flow']
        np.testing.assert_allclose(flow.opening+flow.arrivals+flow.imported-flow.exported-flow.settled,flow.closing,atol=1e-6)
        assert flow.groupby('dc').closing.last().abs().max()<1e-6
        assert np.isclose(flow.arrivals.sum(),(source.est*source.gpu_count).sum())
        assert np.isclose(flow.imported.sum(),flow.exported.sum())
        if action=='risk_local':
            assert not z['jobs'].outsourced.any()
            ref_revenue=z['centers'].sort_values('dc').revenue.to_numpy()
        np.testing.assert_allclose(z['centers'].sort_values('dc').revenue.to_numpy(),ref_revenue)
        if action.startswith('dc'):
            i=int(action[-1])-1
            assert not ((z['bids'].bidder==i)&(z['bids'].status!='pass')).any()
            assert not (z['jobs'].outsourced&(z['jobs'].executor==i)).any()
        match=scheme=='original' and not small
        archive=ROOT/('seller_runs' if action.startswith('dc') else 'runs')/f'{ds}_{off}'/str(seed)/action
        for name,df in z.items():
            if match:
                old=pd.read_parquet(archive/(name+'.parquet'))
                pd.testing.assert_frame_equal(df,old,check_exact=True,check_dtype=False)
            df.to_parquet(dest/(name+'.parquet'),compression='zstd',index=False)
        audit.update(scheme=scheme,action=action,seed=seed,offset=off,matched_archive_tables=len(z) if match else 0,
                     seconds=time.monotonic()-tic,hashes={p.name:digest(p) for p in dest.glob('*.parquet')})
        dump(dest/'verified.json',audit)
    return ds,off,seed,scheme

if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--workers',type=int,default=22)
    args=parser.parse_args()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    cs=stages()
    cfg={k:cs[k] for k in ('risk','risk_local')}
    if args.smoke:
        for c in cfg.values():c.update(hours=8,seeds=[101])
    base=cfg['risk']
    dump(out/'config.json',dict(configs=cfg,actions=ACTIONS,schemes=SCHEMES,seed_offset=MODEL['owner_seed_offset'],
      remainder_rng='[seed,offset,phase,613]',equal='rank U in warm and test separately',iid='floor(4U)',
      dc_action='decline registration only'))
    files=[Path(__file__),*ROOT.glob('*.py'),*ROOT.glob('*.json'),*ROOT.parent.glob('arena_v4/*.py'),
           *ROOT.parent.glob('benchmark_v2/configs/*.json'), ROOT.parent/'arena_time/aemo_5min.csv',ROOT.parent/'benchmark_v2/gridbench.py']
    dump(out/'manifest.json',dict(python=sys.version,pandas=pd.__version__,numpy=np.__version__,
         sha256={str(x.relative_to(ROOT.parent)):digest(x) for x in files}))
    todo=[(d,o,s,scheme,args.smoke,out) for d,offs in base['windows'].items() for o in offs
          for s in base['seeds'] for scheme in SCHEMES]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(run,t) for t in todo]):
            print('verified',*future.result(),flush=True)
    print('PASS',len(todo)*len(ACTIONS),'paths')
