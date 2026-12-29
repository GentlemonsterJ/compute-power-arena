"""Independent rolling day-ahead runs, physical metering and paired comparisons."""
from concurrent.futures import ProcessPoolExecutor
import time,sys
from itertools import product
from types import SimpleNamespace
from inputs_sg import CFG,C,ROOT,R,data,capacity,grid,locked
from dispatch import Dispatch
from clearing import plan
from src.workload import divide
import numpy as np
import pandas as pd

def path(ds,tier,seed,m,hold):
    return (R/'holdout' if hold else R)/ds/tier/str(seed)/m

def system(s,g):
    return (s.demand[:,None]*C['base33_MW_at_10000']/10000*g.dist,
            s.forecast_base[:,None]*C['base33_MW_at_10000']/10000*g.dist)

def public(s):
    return SimpleNamespace(cap=s.cap.copy(),idle=s.idle.copy(),beta=s.beta.copy(),kappa=s.kappa)

def tariff(g,base,actual,rrp,z,method):
    if method in ('S1','S2'):
        return np.tile(rrp[:,None],(1,len(g.b)))
    return g.nodal(base,actual,rrp,z['W'],z['M'])[:,g.b]+z['shadow'][:,None]

def settle(s,e,g,base,pred,m,plans):
    busy,j=e.ledger()
    n=len(s.cap)
    z={k:np.concatenate([r[k] for r in plans]) for k,v in plans[0].items() if isinstance(v,np.ndarray) and k!='hist'}
    z.update(e.diagnostics)
    x=s.idle+s.beta*busy
    rate=tariff(g,base,x,s.rrp,z,m)
    f,v=g.network(base,x)
    pf,pv=g.network(pred,z['x'])
    cf,cv=g.network(pred,z['confirmed'])
    eps=CFG['tol_mw']
    z.update(actual=x,busy=busy,actual_rate=rate,rrp=s.rrp,forecast_price=s.forecast_price,base=base,base_pred=pred,
             plan_flow=pf,plan_voltage=pv,actual_flow=f,actual_voltage=v,confirmed_flow=cf,confirmed_voltage=cv,
             assigned=e.estimated,interface=base.sum(1)+x.sum(1),interface_limit=base.sum(1)+e.F,
             decision_delta=z['x']-z['unshifted'])
    def violations(flow,y):
        over=abs(flow)-g.limits
        if np.isfinite(e.F):over=np.c_[over,y.sum(1)-e.F]
        return 100*(over>eps).mean(),np.maximum(0,over).sum()
    pre,pre_mwh=violations(pf,z['x'])
    actual,actual_mwh=violations(f,x)
    assert actual==0 and v.min()>=g.lo-eps and v.max()<=g.hi+eps
    assert violations(cf,z['confirmed'])[0]==0 and np.max(z['instant_peak'])<=e.F+eps
    assert j.id.is_unique and len(j)==s.n
    assert np.max(abs(z['w']+z['w'].transpose(0,2,1)))<1e-12
    assert np.max(abs(z['p']-z['p'].transpose(0,2,1)))<1e-12
    def add(y,owner=s.owner):
        return np.bincount(owner,np.asarray(y,float),minlength=n)
    mov=e.execute!=s.owner
    work=j.worked.to_numpy()*mov
    jobs=add(np.ones(s.n))
    fee=(x*rate).sum(0)
    bought=add(j.amount);sold=add(j.amount,e.execute)
    assert abs(bought.sum()-sold.sum())<1e-6
    profit=add(j.revenue)+sold-bought-fee-add(j.external)-add(j.fine)
    c=pd.DataFrame(dict(dc=np.arange(n)+1,gpu=s.cap,jobs=jobs,customer=add(j.revenue),fines=add(j.fine),
        transfer=add(j.external),electricity=fee,sold=sold,purchased=bought,sell_h=add(work,e.execute),buy_h=add(work),
        profit=profit,energy=x.sum(0),utilization=100*busy.mean(0)/s.cap,sla=100*divide(add(~j.on_time),jobs),
        scarcity_charge=(z['shadow'][:,None]*x).sum(0) if m not in ('S1','S2') else np.zeros(n)))
    submitted=np.maximum(z['w'],0).sum()
    assert submitted+1e-6>=e.estimated.sum()
    delivered=j.delivered.sum()
    rel=abs(rate-s.rrp[:,None])
    d=pd.DataFrame([{k:l[k] for k in ('ok','trade_ok','outer','inner','impossible','gap','residual')} for l in plans])
    d.insert(0,'day',np.arange(len(plans)))
    d['corrected_hours']=z['correct'].reshape(-1,24).sum(1)
    d['blocked_h']=z['blocked_h'].reshape(-1,24).sum(1)
    d['max_shadow']=z['shadow'].reshape(-1,24).max(1)
    shared=np.isfinite(e.F)
    summary=dict(profit=profit.mean(),cost=float(divide(fee.sum()+j.external.sum(),delivered)),
        coverage=100*delivered/s.runtime.sum(),peak=z['interface'].max(),plan_over=pre,dc_peak=x.sum(1).max(),
        actual_over=actual,max_loading=100*max((abs(f)/g.limits).max(),(z['interface']/z['interface_limit']).max()),
        voltage_min=v.min(),F_MW=e.F if shared else np.nan,shared_util=100*x.sum(1).mean()/e.F if shared else np.nan,
        blocked_pct=100*(z['blocked_h']>0).mean(),binding_pct=100*z['blocked_h'].mean(),
        hit_pct=100*z['correct'].mean() if shared else np.nan,pre_mwh=pre_mwh,actual_mwh=actual_mwh,
        price_mae=rel.mean(),price_max=rel.max(),convergence=100*d.ok.mean(),infeasible=100*d.impossible.mean(),
        corrected=100*z['correct'].mean(),utilization=100*busy.sum()/s.cap.sum()/s.T,sla=100*(~j.on_time).mean(),
        electricity=fee.sum(),energy=x.sum(),traded=work.sum(),planned=submitted,
        unassigned=submitted-e.estimated.sum(),migrated=mov.sum(),unfinished=(~j.completed).sum(),busy=busy.sum(),jobs=s.n,
        t0=s.offset,hours=s.T,days=len(plans),failed_days=(~d.ok).sum(),admm_fail_days=(~d.trade_ok).sum(),
        max_instant=z['instant_peak'].max(),max_admm_gap=d.gap.max(),reference=s.runtime.sum(),delivered=delivered,
        day_ahead_mae_MW=abs(x-z['confirmed']).mean(),scarcity_charge=c.scarcity_charge.sum(),
        passive_wait_h=j.grid_wait.sum(),deferred_jobs=(j.deferral>0).sum(),congestion_days=d.impossible.sum(),
        final_infeasible=0,deferral_gpu_h=(z['cut']/s.beta).sum())
    return summary,c,j,z,d

def simulate(task,save=True,price_scale=1.):
    ds,tier,seed,m,hold=task
    tick=time.perf_counter()
    s=data(ds,seed,hold);g=grid()
    F=capacity(ds,tier)
    s.kappa*=price_scale
    e=Dispatch(s,F)
    base,pred=system(s,g)
    station=public(s)
    plans=[]
    for t in range(0,s.T,24):
        sl=slice(t,t+24)
        r=plan(g,station,e.booked(t),locked(e,t),s.prior[sl],pred[sl],s.forecast_price[sl],F,m)
        e.allocate(t,r)
        plans.append(r)
    summary,c,j,z,d=settle(s,e,g,base,pred,m,plans)
    keys=dict(dataset=ds,tier=tier,seed=seed,method=m)
    total={**keys,**summary}
    if save:
        p=path(*task);p.mkdir(exist_ok=True,parents=True)
        j.to_parquet(p/'jobs.parquet',compression='zstd',index=False)
        c.to_csv(p/'centers.csv',index=False)
        d.to_csv(p/'days.csv',index=False)
        z['iterations']=np.vstack([np.column_stack([np.full(len(it['hist']),u),it['hist']]) for u,it in enumerate(plans)])
        np.savez_compressed(p/'hourly.npz',**z)
        pd.DataFrame([total]).to_csv(p/'summary.csv',index=False)
    return total,c.assign(**keys)

def run(hold):
    tasks=list(product(CFG['datasets'],['original',*CFG['capacity_quantiles']],CFG['seeds'],CFG['methods'],[hold]))
    tasks.sort(key=lambda k:(k[0],k[3]!='S4'))
    tick=time.time()
    out=[]
    with ProcessPoolExecutor(max_workers=CFG['workers']) as pool:
        for i,item in enumerate(pool.map(simulate,tasks)):
            out.append(item)
            if i%20==19:print('holdout' if hold else 'all',i+1,len(tasks),round(time.time()-tick,1),'sec',flush=True)
    label='holdout' if hold else 'main'
    pd.DataFrame([q[0] for q in out]).to_csv(R/(label+'.csv'),index=False)
    pd.concat([q[1] for q in out]).to_csv(R/('holdout_centers.csv' if hold else 'centers.csv'),index=False)

if __name__=='__main__':
    if 'main' in sys.argv:run(False)
    if 'holdout' in sys.argv:run(True)
