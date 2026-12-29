"""Execute paired V5 replays and independently audit seller receipts and learning."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd
from arena_v4.inputs import hardware, cpu_capacity
from arena_v4.run import dump, digest
from ..equal.experiment import allocation
from ..run import frame_for, prepare
from ..stages import stages, ROOT
from ..verify import verify
from .adapter import FeedbackEngine, Seller, method_for, parameters

HERE=Path(__file__).resolve().parent


def audit_trace(y, agents, hw, settings):
    # Reconstruct realized cost from closed grid slots and recorded execution intervals.
    bids=y['bids'].query("status=='valid'")
    assert len(bids)==len(y['bids'].query("status!='pass'"))
    trade=y['jobs'].query("outsourced").set_index('job_id')
    grid=y['grid'].query('q>=0')
    offered={(b.job_id,b.bidder):(b.start,b.unit_price,b.won) for b in bids.itertuples()}
    assert len(offered)==sum(len(a.decisions) for a in agents)==len(bids)
    maxgap=0.
    for a in agents:
        seen=set()
        assert not a.pending and not a.provisional and len(a.decisions)==len(a.feedback)
        meter=grid['price'+str(a.dc+1)].to_numpy()
        origin=grid.hour.to_numpy()
        signed={r['job_id']:r for r in a.decisions}
        assert len(signed)==len(a.decisions)
        cfg=settings['ewa']
        A=np.full(len(settings['grid']),cfg['a0'])
        N=0.
        for rec in a.feedback:
            jid=rec['job_id']
            assert jid not in seen
            seen.add(jid)
            q=signed[jid]
            assert offered[jid,a.dc]==(q['start'],q['unit_price'],rec['won'])
            assert q['time']==rec['submitted']<=rec['settled']<=rec['time']
            if rec['won']:
                j=trade.loc[jid]
                assert j.executor==a.dc and rec['settled']==j.settled and j.payment==rec['paid'] and j.credit==rec['credit']
                overlap=np.maximum(0.,np.minimum(j.end,origin+.25)-np.maximum(j.start,origin))
                elec=np.dot(overlap,meter)*hw[1][a.dc]*j.gpu_count
                assert rec['time']==max(j.settled,math.ceil(4*j.end)/4)
                maxgap=max(maxgap,abs(elec-rec['energy_cost']))
                expected=j.payment-j.credit-elec
            else:
                assert rec['submitted']==rec['time'] and rec['energy_cost']==rec['paid']==rec['credit']==0
                expected=0.
            assert abs(rec['reward']-expected)<1e-8
            if a.learning is not None:
                payout=np.zeros_like(A)
                payout[q['action']]=expected
                A=(cfg['phi']*N*A+payout)/(cfg['rho']*N+1)
                N=cfg['rho']*N+1
                assert abs(rec['N']-N)<1e-9
                assert np.max(abs(A-json.loads(rec['attraction'])))<1e-8
                raw=np.exp((A-A.max())*cfg['lam'])
                assert np.max(abs(raw/raw.sum()-json.loads(rec['probabilities'])))<1e-8
        if a.learning is not None:
            for q in a.decisions:
                u=q['updates']
                if u:
                    last=a.feedback[u-1]
                    assert last['time']<=q['time'] and q['probabilities']==last['probabilities']
                else:
                    assert q['N']==0 and np.ptp(json.loads(q['probabilities']))==0
                if u<len(a.feedback):
                    assert a.feedback[u]['time']>=q['time']
    assert maxgap<1e-8
    return maxgap


def trace_frame(agents,field,base):
    records=[x for a in agents for x in getattr(a,field)]
    if not records:
        return pd.DataFrame(columns=base.split())
    return pd.DataFrame(records).sort_values(['time','dc'],kind='stable').reset_index(drop=True)


def simulate(x, ds, off, seed, c, arm, settings):
    hw=hardware(ds,off)
    cpu=cpu_capacity(hw[2])
    agents=[Seller(i,method_for(arm,i),deepcopy(c),seed,settings) for i in range(4)]
    y=FeedbackEngine(x.copy(),hw,cpu,off,seed,agents,c,c['signal']).run()
    check=verify(y['jobs'],y['grid'],y['centers'],hw,cpu,c['hours'],offset=off,config=c,source=x,
                 orders=y['orders'],bids=y['bids'],ledger_events=y['ledger'])
    f=y['flow']
    np.testing.assert_allclose(f.opening+f.arrivals+f.imported-f.exported-f.settled,f.closing,atol=1e-6)
    assert f.groupby('dc').closing.last().abs().max()<1e-6
    assert np.isclose(f.arrivals.sum(),(x.est*x.gpu_count).sum()) and np.isclose(f.imported.sum(),f.exported.sum())
    check['max_service_cost_error']=audit_trace(y,agents,hw,settings)
    check['policies']=[a.method for a in agents]
    extra={'quotes':trace_frame(agents,'decisions','job_id dc method time unit_price n_registered'),
           'feedback':trace_frame(agents,'feedback','job_id dc method time reward won')}
    check['verified_receipts']=len(extra['feedback'])
    return y,extra,check


def run(args):
    ds,off,seed,cfg,out,settings,small=args
    first=next(iter(cfg.values()))
    x=frame_for(prepare(ds,off,seed),first)
    owners=allocation(x,ds,off,seed)
    x['owner']=owners[first['allocation']].to_numpy().astype(x.owner.dtype)
    part=Path(f'{ds}_{off}')/str(seed)
    t=time.monotonic()
    result=[]
    for arm,c in cfg.items():
        dest=out/part/arm
        dest.mkdir(parents=True)
        tic=time.monotonic()
        try:
            y,extra,check=simulate(x,ds,off,seed,c,arm,settings)
            match=not small and arm=='markup'
            if match:
                old=ROOT/'equal'/'runs'/c['allocation']/part/'risk'
                for k,frame in y.items():
                    pd.testing.assert_frame_equal(frame,pd.read_parquet(old/(k+'.parquet')),check_exact=True,check_dtype=False)
            for key,tab in {**y,**extra}.items():
                tab.to_parquet(dest/(key+'.parquet'),compression='zstd',index=False)
            def hashes(tabs):
                return {k+'.parquet':digest(dest/(k+'.parquet')) for k in tabs}
            check.update(arm=arm,ds=ds,offset=off,seed=seed,inputs=x.attrs,allocation=c['allocation'],
                         matched_archive_tables=len(y) if match else 0,seconds=time.monotonic()-tic,
                         hashes=hashes(y),trace_hashes=hashes(extra))
            dump(dest/'verified.json',check)
            result.append((arm,check['verified_trades'],check['verified_receipts']))
        except Exception:
            (dest/'failure.log').write_text(traceback.format_exc())
            raise
    return str(part),round(time.monotonic()-t,2),result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--suite',choices=['smoke','main','diagnostics','original'],default='main')
    parser.add_argument('--workers',type=int,default=20)
    args=parser.parse_args()
    out=args.out.resolve()
    settings=parameters()
    arms=list(settings['main'])
    if args.suite=='main':
        arms += [f'{k}_dc{i}' for k in settings['rotate'] for i in range(1,5)]
    elif args.suite=='diagnostics':
        arms=settings['diagnostics']
    elif args.suite=='smoke':
        arms+=settings['diagnostics']+['ewa_dc1']
    c=stages()['risk']
    scheme='original' if args.suite=='original' else 'equal'
    small=args.suite=='smoke'
    if small:
        c.update(hours=12,seeds=[101])
    cfg={a:dict(c,allocation=scheme,arm=a,policies=[method_for(a,i) for i in range(4)]) for a in arms}
    out.mkdir(parents=True,exist_ok=False)
    dump(out/'configs.json',cfg)
    dump(out/'parameters.json',settings)
    files=[*ROOT.glob('*.py'),*ROOT.glob('*.json'),ROOT/'equal/experiment.py',*HERE.glob('*.py'),HERE/'params.json',
           *ROOT.parent.glob('arena_v4/*.py'),*ROOT.parent.glob('benchmark_v2/configs/*.json'),
           ROOT.parent/'arena_time/aemo_5min.csv',ROOT.parent/'benchmark_v2/gridbench.py',
           ROOT.parent/'arena_v1/market.py',ROOT.parent/'arena_v1/rules.json',ROOT.parent/'benchmark_v2/inputs/provenance.sha256']
    dump(out/'manifest.json',dict(python=sys.version,pandas=pd.__version__,numpy=np.__version__,suite=args.suite,
         sha256={str(x.relative_to(ROOT.parent)):digest(x) for x in files}))
    todo=[(d,o,s,cfg,out,settings,small) for d,offs in c['windows'].items() for o in offs for s in c['seeds']]
    errors=[]
    with ProcessPoolExecutor(max_workers=min(args.workers,len(todo))) as pool:
        pending={pool.submit(run,t):t[:3] for t in todo}
        for future in as_completed(pending):
            try:
                print(*future.result(),flush=True)
            except Exception:
                errors.append(pending[future])
                traceback.print_exc()
    if errors:
        raise RuntimeError(errors)
    print('PASS',len(todo)*len(arms),'paths',flush=True)

if __name__=='__main__':
    main()
