"""Recompute each path from D arrivals, without importing prior outcomes into the market."""
import argparse, json, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from arena_v4.inputs import hardware, cpu_capacity
from arena_v4.run import dump, digest
from arena_v5.analyze import W
from arena_v5.equal.experiment import allocation
from arena_v5.recent.run import prepare, frame_for, audit_trace, trace_frame, verify
from arena_v5.recent.report import run_stats, FROZEN
from arena_v5.stages import ROOT
from .rights import Manager, Replay

HERE=Path(__file__).resolve().parent
V5=ROOT/'recent/archive/main'
V5M=ROOT/'interaction_audit/results'
CONFIG=json.loads((HERE/'config.json').read_text())
CFG=json.loads((V5/'configs.json').read_text())['markup']
PRICES=json.loads((V5/'parameters.json').read_text())
ARMS=CONFIG['pricing']+[f'{m}_dc{i}' for m in CONFIG['rotate'] for i in range(1,5)]

def arm_methods(arm):
    name,_,target=arm.partition('_dc')
    if not target:
        return [arm]*4
    if name in ('rights','others'):
        return ['markup']*4
    other={'fp':'markup','markup':'fp'}[name]
    return [name if int(target)==i+1 else other for i in range(4)]

@lru_cache(maxsize=5)
def inputs(ds,off,seed,hours):
    x=frame_for(prepare(ds,off,seed),dict(CFG,hours=hours))
    x['owner']=allocation(x,ds,off,seed)['equal'].to_numpy().astype(x.owner.dtype)
    return x

def planned(sim,y,hw):
    g=y['grid'].loc[lambda z:(z.q>=0)&(z.q<sim.hours*4)]
    plan=hw[0]+4*np.asarray(sim.submissions)*hw[1]
    actual=g[[f'mw{i}' for i in range(1,5)]].to_numpy()
    def score(p):
        return sim.supply.grid.clear(p,g.demand_mw.to_numpy(),g.base_price.to_numpy())
    pre,post=score(plan),score(actual)
    assert pre['ratio'].shape==(4*sim.hours,37)
    np.testing.assert_allclose(post['actual_ratio'].max(axis=1)*100,g.max_line_pct,atol=1e-8)
    def rate(m):return 100*np.mean(m>1.+1e-8)
    df=pd.DataFrame(plan,columns=['plan_mw'+str(i) for i in range(1,5)])
    df['q']=g.q.to_numpy()
    df['max_planned_pct']=pre['ratio'].max(axis=1)*100
    df['line_count_over']=(pre['ratio']>1+1e-8).sum(axis=1)
    return df,dict(planned_overload=rate(pre['ratio']),measured_before_pct=rate(post['ratio']),
                   measured_after_pct=rate(post['actual_ratio']),max_planned_pct=100*pre['ratio'].max(),
                   mae_mw=np.abs(plan-actual).mean())

def outputs(sim,y,hw):
    def tab(rows,cols):return pd.DataFrame(rows,columns=cols.split())
    plan,metrics=planned(sim,y,hw)
    market=sim.market
    s=tab(market.screens,'time dc job_id candidate_start reserve_block quota_block')
    h=tab(market.sales,'time dc job_id block debit_h sold_before_h limit_h')
    b=tab(sim.batch_counts,'time dc moves')
    p=tab(market.plans,'time dc block demand24_h keep_cards limit_h sold_h')
    j=y['jobs']
    enabled=[a.dc for a in sim.agents if a.rights & {'quota','reserve'}]
    wins=j[j.outsourced & j.executor.isin(enabled)].set_index('job_id')
    assert set(wins.index)==set(h.job_id)
    if len(h):
        np.testing.assert_allclose(h.groupby('job_id').debit_h.sum().reindex(wins.index),wins.est*wins.gpu_count,atol=1e-8)
        np.testing.assert_allclose(h.groupby(['dc','block']).debit_h.cumsum(),h.sold_before_h+h.debit_h,atol=1e-8)
        q=h[h.dc.isin([a.dc for a in sim.agents if 'quota' in a.rights])]
        assert (q.sold_before_h+q.debit_h<=q.limit_h+1e-9).all()
    assert b.moves.sum()==y['schedule'].action.eq('batch_revision').sum()
    assert len(s)-sum(keep or quota for _,_,_,_,keep,quota in market.screens)==sum(len(a.decisions) for a in sim.agents if a.dc in enabled)
    metrics.update(reserve_blocks=int(s.reserve_block.sum()),quota_blocks=int(s.quota_block.sum()),
                   batch_moves=int(b.moves.sum()),batch_multi=int(sum(n>1 for _,_,n in sim.batch_counts)),
                   revisions=int(j.revisions.sum()),screened=len(s))
    return dict(plan=plan,screen=s,sales=h,actions=p,batches=b,
          quotes=trace_frame(sim.agents,'decisions','job_id dc method time unit_price n_registered'),
          feedback=trace_frame(sim.agents,'feedback','job_id dc method time reward won')),metrics

def one(ds,off,seed,stage,arm,out,hours):
    tick=time.monotonic()
    rel=Path(f'{ds}_{off}')/str(seed)
    dest=out/stage/rel/arm
    dest.mkdir(parents=True,exist_ok=False)
    x=inputs(ds,off,seed,hours)
    hw=hardware(ds,off)
    cpu=cpu_capacity(hw[2])
    policies=arm_methods(arm)
    c=dict(CFG,arm=arm,policies=policies,hours=hours,**{k:CONFIG[k] for k in ('block_h','keep_fraction','batch_limit','batch_min_gain')})
    private_keys={'arm','policies','policy','seeds','windows','allocation'}
    visible={k:v for k,v in c.items() if k not in private_keys}
    agents=[Manager(i,m,deepcopy(visible),seed,deepcopy(PRICES)) for i,m in enumerate(policies)]
    for a in agents:
        on=not arm.startswith('rights_dc') or a.dc+1==int(arm[-1])
        if arm.startswith('others_dc'):
            on=a.dc+1!=int(arm[-1])
        a.rights=frozenset(CONFIG['stages'][stage] if on else [])
    try:
        sim=Replay(x.copy(),hw,cpu,off,seed,agents,c,c['signal'])
        y=sim.run()
        check=verify(y['jobs'],y['grid'],y['centers'],hw,cpu,hours,offset=off,config=c,source=x,
                     orders=y['orders'],bids=y['bids'],ledger_events=y['ledger'])
        f=y['flow']
        np.testing.assert_allclose(f.opening+f.arrivals+f.imported-f.exported-f.settled,f.closing,atol=1e-6)
        assert f.groupby('dc').closing.last().abs().max()<1e-6
        assert np.isclose(f.arrivals.sum(),(x.est*x.gpu_count).sum()) and np.isclose(f.imported.sum(),f.exported.sum())
        check['max_service_cost_error']=audit_trace(y,agents,hw,PRICES)
        extra,meters=outputs(sim,y,hw)
        match=stage=='control' and hours==168 and not arm.startswith('rights_dc')
        if match:
            old=V5M/rel/(arm+'_others_fp') if arm.startswith('markup_dc') else V5/rel/arm
            for name,tab in y.items():
                pd.testing.assert_frame_equal(tab,pd.read_parquet(old/(name+'.parquet')),check_dtype=False,check_exact=True)
        for name,tab in {**y,**extra}.items():
            tab.to_parquet(dest/(name+'.parquet'),compression='zstd',index=False)
        def hashes(tabs):return {k+'.parquet':digest(dest/(k+'.parquet')) for k in tabs}
        check.update(arm=arm,ds=ds,stage=stage,offset=off,seed=seed,policies=policies,rights=[sorted(a.rights) for a in agents],
                     inputs=x.attrs,allocation='equal',matched_archive_tables=len(y) if match else 0,
                     seconds=time.monotonic()-tick,hashes=hashes(y),trace_hashes=hashes(extra))
        dump(dest/'verified.json',check)
        key=dict(stage=stage,window=W[off],seed=seed,arm=arm)
        m,sites,cohort=run_stats(dest,key,hours)
        pd.testing.assert_frame_equal(cohort,x[FROZEN].sort_values('job_id').reset_index(drop=True),check_exact=True,check_dtype=False)
        m.update(meters,matched_archive_tables=check['matched_archive_tables'])
        return m,sites
    except Exception:
        (dest/'failure.log').write_text(traceback.format_exc())
        raise

def group(data):
    ds,off,seed,stage,arms,out,hours=data
    return [one(ds,off,seed,stage,arm,out,hours) for arm in arms]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('output',type=Path)
    ap.add_argument('--workers',type=int,default=26)
    ap.add_argument('--suite',choices=['smoke','main','solo'],default='main')
    ap.add_argument('--stages',nargs='+',choices=CONFIG['stages'])
    a=ap.parse_args()
    out=a.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    smoke=a.suite=='smoke'
    solo=a.suite=='solo'
    st=a.stages or (['full','reserve','quota','batch'] if solo else list(CONFIG['stages']))
    seeds=[101] if smoke else CFG['seeds']
    hours=12 if smoke else CFG['hours']
    arms=([f'{side}_dc{i}' for side in ('rights','others') for i in range(1,5)] if solo else (['markup','ewa','markup_dc1'] if smoke else ARMS))
    files=[HERE/p for p in ('run.py','rights.py','batch.py','config.json')]+list(ROOT.glob('*.py'))+list((ROOT/'recent').glob('*.py'))+[ROOT/'equal/experiment.py',V5/'parameters.json',V5/'configs.json',ROOT.parent/'benchmark_v2/gridbench.py',ROOT.parent/'arena_time/aemo_5min.csv']+list((ROOT.parent/'arena_v4').glob('*.py'))
    dump(out/'config.json',dict(runtime=CONFIG,base=dict(CFG,hours=hours),stages=st,arms=arms,seeds=seeds,prices=PRICES,
                   python=sys.version,pandas=pd.__version__,numpy=np.__version__,sha256={str(x.relative_to(ROOT.parent)):digest(x) for x in files}))
    tasks=[(ds,off,s,k,arms[b:b+3],out,hours) for k in st for ds,offs in CFG['windows'].items()
           for off in (offs[:1] if smoke else offs[::-1]) for s in seeds for b in range(0,len(arms),3)]
    tic=time.monotonic()
    rows=[]; sites=[]; errors=[]
    with ProcessPoolExecutor(a.workers) as pool:
        pending={pool.submit(group,t):t[:5] for t in tasks}
        for future in as_completed(pending):
            try:
                for m,ss in future.result():
                    rows.append(m)
                    sites.extend(ss)
                if len(rows)%30<3 or smoke:
                    print(len(rows),'/',len(arms)*len(st)*len(seeds)*(2 if smoke else 4),round(time.monotonic()-tic,1),pending[future],flush=True)
            except Exception:
                traceback.print_exc()
                errors.append(pending[future])
    for name,rr in [('market',rows),('center',sites)]:
        if rr:
            key=['stage','window','seed','arm']+(['dc'] if name=='center' else [])
            z=pd.DataFrame(rr).sort_values(key)
            assert not z.duplicated(key).any()
            z.to_csv(out/(name+'_seeds.csv'),index=False)
    if errors:
        dump(out/'errors.json',errors)
        raise RuntimeError(errors[:3])
    print('PASS',len(rows),'replays',sum(r['matched_archive_tables'] for r in rows),'V5 tables identical',round(time.monotonic()-tic,1),'s',flush=True)

if __name__=='__main__':
    main()
