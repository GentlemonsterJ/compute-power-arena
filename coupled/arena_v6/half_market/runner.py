"""Paired public procurement trial. No prior auction or execution is replayed into a decision."""
from pathlib import Path
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor,as_completed
from time import monotonic
import argparse
import json
import traceback
import pandas as pd
import numpy as np
from arena_v6.balanced_gpu.run import v,alternatives,layout_in_worker,dump,digest,W,HERE as ARCH
from arena_v6.balanced_gpu.deviation import profile
from .market import PublicReplay,partition
from .four_fp import FourManager

HERE=Path(__file__).resolve().parent
HOM=['park','ewa','fp']
ROT=[f'{kind}_dc{i}' for kind in ('park','fp') for i in range(1,5)]

def run_path(ds,off,seed,layout,arm,hours=168,public=True):
    x=v.inputs(ds,off,seed,hours)
    pub=partition(x,seed,off) if public else frozenset()
    policies=profile(arm) if arm in ROT else [arm]*4
    c=dict(v.CFG,arm=arm,policies=policies,hours=hours,**{k:v.CONFIG[k] for k in ('block_h','keep_fraction','batch_limit','batch_min_gain')})
    visible={k:w for k,w in c.items() if k not in {'arm','policies','policy','seeds','windows','allocation'}}
    agents=[FourManager(i,a,deepcopy(visible),seed,deepcopy(v.PRICES)) for i,a in enumerate(policies)]
    for a in agents:a.rights=frozenset(v.CONFIG['stages']['full'])
    with layout_in_worker(ds,off,alternatives(ds,off)[layout]) as (hw,cpu):
        sim=PublicReplay(x.copy(),hw,cpu,off,seed,agents,c,c['signal'],public_ids=pub)
        y=sim.run()
    return x,sim,y

def check(sim,x,y,off):
    from .checks import verify_path
    hw=sim.hw
    j=y['jobs']
    audit=verify_path(y,hw,sim.cpu_caps,sim.hours,off,dict(sim.c,seed=sim.market.seed),x)
    a=j.public & (j.owner>=0)
    f=y['flow']
    assert np.isclose(f.arrivals.sum(),(j.est*j.gpu_count)[j.owner>=0].sum())
    np.testing.assert_allclose(f.opening+f.arrivals+f.imported-f.exported-f.settled,f.closing,atol=1e-6)
    assert f.groupby('dc').closing.last().abs().max()<1e-6
    # Map both kinds of awards onto the existing quote/receipt audit schema only.
    wins=j.copy()
    wins.loc[a,'outsourced']=True
    wins.loc[a,'payment']=j.loc[a,'customer']
    wins.loc[a,'credit']=j.loc[a,'fine']
    trace={**y,'jobs':wins}
    audit['reward_error']=v.audit_trace(trace,sim.agents,hw,v.PRICES)
    extra,meters=v.outputs(sim,trace,hw)
    assert meters['measured_after_pct']==0
    for table in ('quotes','feedback'):
        extra[table]['public']=extra[table].job_id.isin(sim.public_ids)
    audit.update(verified=True,total_orders=int((j.arrival>=0).sum()),public_count=len(sim.public_ids),
        public_signed=int(a.sum()),seed=sim.market.seed,policies=[ag.method for ag in sim.agents])
    return audit,extra,meters

def metrics(y,key,hours,cert,meters):
    j=y['jobs'].query('arrival>=0').copy()
    j['h']=j.gpu_count*j.actual
    p=j[j.public]
    awarded=p[p.owner>=0]
    local=j[~j.public]
    o=y['orders'].query('time>=0')
    a=o[o.route=='public']
    b=y['bids'].query('status=="valid"')
    grid=y['grid'].query('0<=q<@hours*4')
    c=y['centers']
    bills=c.electricity.sum()+c.transfer.sum()
    good=j[j.status=='on_time']
    busy=grid[['busy_h'+str(i) for i in range(1,5)]].sum().to_numpy()
    reps=[]
    for i,r in c.set_index('dc').iterrows():
        mine=awarded[awarded.owner==i]
        f=y['feedback'].query('dc==@i and won and public')
        assert len(mine)==len(f)
        private=local[local.owner==i]
        sale=local[local.outsourced & (local.executor==i)]
        buy=private[private.outsourced]
        reps.append(dict(**key,dc=i+1,**r.to_dict(),orders=len(private)+len(mine),
            sell_n=len(sale),buy_n=len(buy),bid_count=int((b.bidder==i).sum()),
            local_n=len(private),local_rev=private.customer.sum(),public_n=len(mine),
            public_rev=mine.customer.sum(),public_fine=mine.fine.sum(),
            public_electricity=f.energy_cost.sum(),public_margin=f.reward.sum(),
            public_positive=int((f.reward>1e-7).sum()),public_bids=int(((b.bidder==i)&(b.owner==-1)).sum()),
            gpu_util=100*busy[i]/(hours*r.gpus)))
    df=pd.DataFrame(reps)
    np.testing.assert_allclose(df.revenue,df.local_rev+df.public_rev,atol=1e-7)
    np.testing.assert_allclose(df.public_margin,df.public_rev-df.public_fine-df.public_electricity,atol=1e-7)
    assert (len(p)==len(a)==cert['verified_public']) and len(awarded)==cert['verified_public_wins']
    # Preserve the original customer budget for the loss decomposition (no hypothetical cash entries).
    unsigned=p[p.owner<0]
    delta=p.budget.sum()-awarded.customer.sum()
    np.testing.assert_allclose(j.budget.sum()-c.revenue.sum(),delta,atol=1e-7)
    m=dict(**key,jobs=len(j),reference_h=j.h.sum(),budget=j.budget.sum(),public_n=len(p),public_h=p.h.sum(),
        public_budget=p.budget.sum(),lost_unsigned=unsigned.budget.sum(),price_gap=(awarded.budget-awarded.customer).sum(),
        public_reg=int((a.registered>0).sum()),public_multi=int((a.valid>=2).sum()),public_4=int((a.valid==4).sum()),
        awarded=len(awarded),rejected=len(unsigned),above_budget=int((a.decision=='over_budget').sum()),
        no_registration=int((a.decision=='no_registration').sum()),public_ties=cert['public_ties'],
        public_on=int((awarded.status=='on_time').sum()),public_ontime_h=awarded[awarded.status=='on_time'].h.sum(),
        public_rev=df.public_rev.sum(),local_rev=df.local_rev.sum(),public_fine=df.public_fine.sum(),
        public_margin=df.public_margin.sum(),public_positive=df.public_positive.sum(),public_electricity=df.public_electricity.sum(),
        public_bid_h=(awarded.contract*awarded.gpu_count).sum(),public_bids=df.public_bids.sum(),
        ask=int(o.ask.sum()),multi=int((o.valid>=2).sum()),trades=int(j.outsourced.sum()),service=c.sold.sum(),
        coverage=100*good.h.sum()/j.h.sum(),ontime=100*len(good)/len(j),ontime_h=good.h.sum(),
        electricity=c.electricity.sum(),profit=c.profit.mean(),profit_total=c.profit.sum(),fines=c.fines.sum(),
        auction=c.auction.sum(),transfer=c.transfer.sum(),gpu_util=100*busy.sum()/(hours*c.gpus.sum()),
        delivery_cost=bills/good.h.sum() if good.h.sum() else np.nan,peak=(grid.base_mw+grid.dc_mw).max(),
        dc_peak=grid.dc_mw.max(),**meters)
    return m,reps

def work(task):
    ds,off,seed,layout,arm,hours,out=task
    dest=out/layout/f'{ds}_{off}'/str(seed)/arm
    dest.mkdir(parents=True,exist_ok=False)
    start=monotonic()
    try:
        x,sim,y=run_path(ds,off,seed,layout,arm,hours)
        audit,extra,meters=check(sim,x,y,off)
        if hours==168:
            control=ARCH/'data'/layout/'full'/f'{ds}_{off}'/str(seed)/(arm if arm in HOM else ('park' if arm.startswith('fp_') else 'fp'))
            frozen=pd.read_parquet(control/'jobs.parquet',columns=v.FROZEN)
            pd.testing.assert_frame_equal(frozen.sort_values('job_id').reset_index(drop=True),
                x[v.FROZEN].sort_values('job_id').reset_index(drop=True),check_exact=True,check_dtype=False)
        out_y={**y,**extra}
        ctx=dict(window=W[off],seed=seed,layout=layout,arm=arm)
        m,sites=metrics(out_y,ctx,hours,audit,meters)
        for name,t in out_y.items():
            t.to_parquet(dest/(name+'.parquet'),compression='zstd',index=False)
        audit['hashes']={name:digest(dest/(name+'.parquet')) for name in out_y}
        dump(dest/'verified.json',{**ctx,**audit,'seconds':monotonic()-start})
        return m,sites
    except Exception:
        (dest/'failure.log').write_text(traceback.format_exc())
        raise

def main():
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=27)
    p.add_argument('--smoke',action='store_true')
    opts=p.parse_args()
    out=opts.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    hours=24 if opts.smoke else 168
    seeds=[101] if opts.smoke else v.CFG['seeds']
    arms=HOM+(['fp_dc2'] if opts.smoke else ROT)
    tasks=[]
    for arm in arms:
        for ds,offs in v.CFG['windows'].items():
            for off in offs:
                layouts=[k for k,rec in alternatives(ds,off).items() if rec['balanced']]
                tasks.extend((ds,off,s,k,arm,hours,out) for k in (layouts[:1] if opts.smoke else layouts) for s in seeds)
    dump(out/'design.json',dict(hours=hours,seeds=seeds,public='floor(N/2) live, balanced retained counts, salt 503042',
        warm='private, identical to V6',auction='reverse first price, budget = original customer, deadline = original due',
        sla='absolute original',public_rejected='zero cash, no resources, kept in denominator',public_quota='V6 firm',
        roles={a:profile(a) if a in ROT else [a]*4 for a in arms},rules=v.CONFIG,base=v.CFG,pricing=v.PRICES,scenarios=len(tasks),
        sha256={n.name:digest(n) for n in HERE.glob('*.py')},control_config=digest(ARCH/'data/config.json')))
    market=[];centers=[]
    t=monotonic()
    with ProcessPoolExecutor(opts.workers) as pool:
        futures=[pool.submit(work,k) for k in tasks]
        for f in as_completed(futures):
            m,dc=f.result()
            market.append(m);centers.extend(dc)
            if len(market)%25==0 or len(market)==len(tasks):
                print(len(market),'/',len(tasks),round(monotonic()-t,1),flush=True)
                for n,rows in [('market',market),('centers',centers)]:
                    idx=['window','layout','seed','arm']+(['dc'] if n=='centers' else [])
                    table=pd.DataFrame(rows).sort_values(idx)
                    assert not table.duplicated(idx).any()
                    table.to_csv(out/(n+'.tmp'),index=False)
                    (out/(n+'.tmp')).replace(out/(n+'.csv'))
    print('PASS',len(market),'paths')
if __name__=='__main__':
    main()
