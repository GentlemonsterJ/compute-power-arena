"""Matched half-market ablations. No outcome table enters an agent's observation."""
import argparse,json,traceback
from pathlib import Path
from copy import copy,deepcopy
from concurrent.futures import ProcessPoolExecutor,as_completed
from time import monotonic
import numpy as np
import pandas as pd
from arena_v6.half_market.runner import HOM, ROT, W, alternatives, layout_in_worker, v, partition, profile, metrics, dump,digest,HERE as OLD
from .terms import Site,CONFIG
from .market import CustomerReplay
from .checks import verify_path

HERE=Path(__file__).resolve().parent
def run_path(ds,off,seed,layout,arm,hours,stage):
    x=v.inputs(ds,off,seed,hours)
    pub=partition(x,seed,off)
    policies=profile(arm) if arm in ROT else [arm]*4
    flags=CONFIG['channels'][stage]
    c=dict(v.CFG,hours=hours,**flags,**{k:v.CONFIG[k] for k in ('block_h','keep_fraction','batch_limit','batch_min_gain')})
    visible={k:w for k,w in c.items() if k not in {'arm','policies','policy','seeds','windows','allocation'}}
    agents=[Site(i,a,deepcopy(visible),seed,deepcopy(v.PRICES)) for i,a in enumerate(policies)]
    for a in agents:a.rights=frozenset(v.CONFIG['stages']['full'])
    with layout_in_worker(ds,off,alternatives(ds,off)[layout]) as (hw,cpu):
        sim=CustomerReplay(x.copy(),hw,cpu,off,seed,agents,c,c['signal'],public_ids=pub)
        y=sim.run()
    return x,sim,y

def check(sim,x,y,off):
    hw=sim.hw
    j=y['jobs']
    audit=verify_path(y,hw,sim.cpu_caps,sim.hours,off,dict(sim.c,seed=sim.market.seed),x)
    a=j.public & (j.owner>=0)
    f=y['flow']
    assert np.isclose(f.arrivals.sum(),(j.est*j.gpu_count)[j.owner>=0].sum())
    np.testing.assert_allclose(f.opening+f.arrivals+f.imported-f.exported-f.settled,f.closing,atol=1e-6)
    assert f.groupby('dc').closing.last().abs().max()<1e-6
    wins=j.copy()
    wins.loc[a,'outsourced']=True
    wins.loc[a,'payment']=j.loc[a,'customer']
    wins.loc[a,'credit']=j.loc[a,'fine']
    trace={**y,'jobs':wins}
    merged=copy(sim)
    if sim.c['split']:
        merged.agents=sim.agents+sim.sellers
        errors=[]
        for agents,public in [(sim.agents,False),(sim.sellers,True)]:
            b=trace['bids']
            values={**trace,'bids':b[b.owner.eq(-1)==public]}
            errors.append(v.audit_trace(values,agents,hw,agents[0].settings))
        audit['reward_error']=max(errors)
    else:
        audit['reward_error']=v.audit_trace(trace,sim.agents,hw,v.PRICES)
    extra,meters=v.outputs(merged,trace,hw)
    assert meters['measured_after_pct']==0
    for name in ('quotes','feedback'):
        extra[name]['public']=extra[name].job_id.isin(sim.public_ids)
    if sim.c['disclose']:
        rec=pd.DataFrame([r for agent in sim.sellers for r in agent.assessments])
        assert not any(a.risk_pending for a in sim.sellers)
        assert len(rec)==4*len(sim.public_ids) and not rec.duplicated(['job_id','dc']).any()
        if len(rec):
            ref=x.set_index('job_id').loc[rec.job_id]
            np.testing.assert_allclose(rec.late_per_hour,ref.delay_penalty_rate/ref.customer)
            np.testing.assert_allclose(rec.termination,ref.termination_penalty/ref.customer)
            np.testing.assert_allclose(rec.time,ref.arrival)
            assert (rec.reason=='quoted').sum()==extra['quotes'].public.sum()
        extra['prebid']=rec
        audit['verified_assessments']=len(rec)
    audit.update(verified=True,total_orders=int((j.arrival>=0).sum()),public_count=len(sim.public_ids),
        public_signed=int(a.sum()),seed=sim.market.seed,policies=[ag.method for ag in sim.agents])
    return audit,extra,meters

def work(task):
    ds,off,seed,layout,arm,hours,out,stage=task
    rel=Path(layout)/f'{ds}_{off}'/str(seed)/arm
    dest=out/stage/rel
    dest.mkdir(parents=True,exist_ok=False)
    start=monotonic()
    try:
        x,sim,y=run_path(ds,off,seed,layout,arm,hours,stage)
        audit,extra,meters=check(sim,x,y,off)
        if hours==168:
            old=OLD/'results'/rel
            ref=pd.read_parquet(old/'jobs.parquet',columns=['job_id','arrival','actual','public','budget','frozen_owner','due','hard','contract'])
            pd.testing.assert_frame_equal(ref,y['jobs'][list(ref.columns)],check_exact=True,check_dtype=False)
        out_y={**y,**extra}
        ctx=dict(window=W[off],seed=seed,layout=layout,arm=arm)
        m,sites=metrics(out_y,ctx,hours,audit,meters)
        for name,t in out_y.items():
            t.to_parquet(dest/(name+'.parquet'),compression='zstd',index=False)
        audit['hashes']={name:digest(dest/(name+'.parquet')) for name in out_y}
        dump(dest/'verified.json',{**ctx,**audit,'stage':stage,'seconds':monotonic()-start})
        return stage,m,sites
    except Exception:
        (dest/'failure.log').write_text(traceback.format_exc())
        raise

def main():
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=28)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--stages',nargs='+',choices=list(CONFIG['channels']),default=list(CONFIG['channels']))
    opts=p.parse_args()
    out=opts.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    hours=24 if opts.smoke else 168
    seeds=[101] if opts.smoke else v.CFG['seeds']
    tasks=[];results={}
    for stage in opts.stages:
        base=out/stage
        base.mkdir(exist_ok=False)
        arms=HOM+((['fp_dc2'] if opts.smoke else ROT) if stage=='full' else [])
        paths=[]
        for arm in arms:
            for ds,offs in v.CFG['windows'].items():
                for off in offs:
                    layouts=[k for k,rec in alternatives(ds,off).items() if rec['balanced']]
                    paths.extend((ds,off,s,k,arm,hours,out,stage) for k in (layouts[:1] if opts.smoke else layouts) for s in seeds)
        dump(base/'design.json',dict(hours=hours,seeds=seeds,stage=stage,public=CONFIG,
            roles={a:profile(a) if a in ROT else [a]*4 for a in arms},rules=v.CONFIG,base=v.CFG,pricing=v.PRICES,scenarios=len(paths),
            sha256={n.name:digest(n) for n in HERE.glob('*.py')},control_config=digest(OLD/'results/design.json')))
        tasks+=paths
        results[stage]=([],[],len(paths))
    t=monotonic()
    with ProcessPoolExecutor(opts.workers) as pool:
        futures=[pool.submit(work,k) for k in tasks]
        for idx,f in enumerate(as_completed(futures),1):
            stage,m,dc=f.result()
            market,centers,npaths=results[stage]
            market.append(m);centers.extend(dc)
            if len(market)%50==0 or len(market)==npaths:
                print(idx,'/',len(tasks),stage,len(market),'/',npaths,round(monotonic()-t,1),flush=True)
                for n,rows in [('market',market),('centers',centers)]:
                    order=['window','layout','seed','arm']+(['dc'] if n=='centers' else [])
                    table=pd.DataFrame(rows).sort_values(order)
                    assert not table.duplicated(order).any()
                    table.to_csv(out/stage/(n+'.tmp'),index=False)
                    (out/stage/(n+'.tmp')).replace(out/stage/(n+'.csv'))
    print('PASS',len(tasks),'paths')
if __name__=='__main__':main()
