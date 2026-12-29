"""Offline evaluation. Financial statements for testing cohort only, physical system includes carry-in."""
from pathlib import Path
import gzip,json,sys,os
from functools import lru_cache
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from scenarios import ROOT,market
from grid6 import make_power
import tradeaudit
from evolve import save

def div(a,b):return a/b if b else np.nan
def frac(a,b):return 100*div(a,b)
def occupation(j,t0,end):
    out=np.zeros((end-t0,4))
    for x in j.loc[j.start.notna() & (j.worked_h>0)].itertuples():
        lo=max(t0,x.start); hi=min(end,x.start+x.worked_h/x.gpu)
        if hi>lo:
            idx=np.arange(int(lo),int(np.ceil(hi)))
            out[idx-t0,x.executor]+=np.maximum(0,np.minimum(hi,idx+1)-np.maximum(lo,idx))*x.gpu
    return out

def accounts(j,h,s):
    w=s.w; end=s.end
    u=occupation(j,w,end)
    el=((u*s.beta+s.idle)*h['price'][w:end]).sum(axis=0)
    paid=j.settled<=end+1e-9
    def total(v,executor=False):
        keys=j.executor if executor else j.owner
        return np.bincount(keys,weights=np.asarray(v,float),minlength=4)
    return pd.DataFrame(dict(dc=np.arange(4),customer=total(j.customer*paid),sold=total(j.service*paid,True),
          bought=total(j.service*paid),electricity=el,transfer=total(j.transfer),auction=total(j.inquiry),fines=total(j.fine*paid)))
def balance(c):return (c.customer+c.sold-c.bought-c.electricity-c.transfer-c.auction-c.fines).to_numpy()
def window_profit(jobs,h,s):return balance(accounts(jobs[jobs.arrival>=s.w],h,s))
def lifecycle(j,allj,h,s):
    # Total executed task energy through the last contract, plus a mechanical continuation
    # of running jobs with no new arrivals. Incremental task cost after the common window.
    end=s.end
    term=allj.stopped if 'stopped' in allj else pd.Series(np.nan,index=allj.index)
    finish=np.minimum((allj.start+allj.actual).to_numpy(),term.fillna(np.inf).to_numpy())
    f=allj.copy()
    f['worked_h']=((finish-f.start)*f.gpu).fillna(0)
    final=max(s.T,int(np.ceil(np.nanmax(finish)))) if np.isfinite(finish).any() else s.T
    cap=min(final,len(market())-s.offset)
    ftest=f[f.arrival>=s.w]
    actual=np.zeros(4); est=np.zeros(4)
    if cap>end:
        usage=occupation(ftest,end,cap)
        price=h['price'][end:]
        if cap>s.T:
            busy=occupation(f,s.T,cap)
            assert (busy<=s.cap+1e-6).all()
            ix=market().iloc[s.offset+s.T:s.offset+cap]
            extra=make_power(s.cfg,s).clear(s.idle+s.beta*busy,ix.TOTALDEMAND.to_numpy(),ix.RRP.to_numpy())
            price=np.vstack([price,extra['price']])
        actual=(usage*price*s.beta).sum(0)
    avg=h['price'][end-24:end].mean(0)
    for x in j[j.settled>end].itertuples():
        if x.start<end:
            # Only prior state and forecaster estimate, no finish timestamp used.
            rem=max(1.,x.start+x.est-end)
        else:rem=x.est
        est[x.executor]+=avg[x.executor]*s.beta[x.executor]*x.gpu*rem
    still=(j.start<end)&((j.start+j.worked_h/j.gpu>end+1e-9)|(j.finish.isna()&(j.start+j.worked_h/j.gpu>=end-1e-9)))
    for x in j[still&(j.settled<=end)].itertuples():
        est[x.executor]+=avg[x.executor]*s.beta[x.executor]*x.gpu*max(1.,x.start+x.est-end)
    return est,actual,final-cap,int(still.sum()),int((j.settled>end).sum())
def clipped_window(j,end):
    cohort=j.copy()
    cohort['worked_h']=np.minimum(j.worked_h,(end-j.start).clip(lower=0).fillna(0)*j.gpu)
    return cohort

def perf(j):
    ref=j.gpu*j.actual; H=ref.sum()
    err=j.est-j.actual; nr=len(j)
    e=dict(jobs=nr,reference_h=H,forecast_h=(j.est*j.gpu).sum(),ratio=div((j.est*j.gpu).sum(),H),
       mae=err.abs().mean(),rmse=np.sqrt((err**2).mean()),medae=err.abs().median(),
       wait_h=(j.start-j.arrival).mean(),weighted_wait_h=div(((j.start-j.arrival)*ref).sum(),ref[j.start.notna()].sum()),
       completed_h=ref[j.success].sum(),worked_h=j.worked_h.sum(),sla_penalty=j.fine.sum(),contract_revenue=j.customer.sum(),
       penalty_revenue_pct=frac(j.fine.sum(),j.customer.sum()),income_per_ref=div(j.customer.sum(),H),
       price_per_worked_h=div(j.customer.sum(),j.worked_h.sum()))
    for key,z in dict(zero=j.actual<=j.due-j.arrival+1e-9,zero_hard=j.actual>j.hard-j.arrival+1e-9,
       over=j.reserve>j.actual+1e-9,under=j.reserve<j.actual-1e-9,ontime=j.on_time,late=j.success&~j.on_time,
       failed=~j.success,started_failed=~j.success&j.start.notna(),sla=~j.on_time,unstarted=j.start.isna(),
       continued=j.start+j.worked_h/j.gpu>j.hard+1e-8,shifted=j.deferred,executed=j.start.notna(),
       asked=j.asked,outsourced=j.outsourced).items():
        e[key+'_n']=z.sum();e[key+'_pct']=frac(z.sum(),nr)
        e[key+'_h']=ref[z].sum();e[key+'_work_pct']=frac(e[key+'_h'],H)
    e['post_h']=((j.start+j.worked_h/j.gpu-j.hard).clip(lower=0)*j.gpu).sum()
    e['post_pct']=frac(e['post_h'],e['worked_h'])
    e['zero_late_fines']=j.fine[j.arrival+j.actual>j.due+1e-9].sum()
    e['unstarted_fines']=j.fine[j.start.isna()].sum()
    return e
def score(q):
    p=q.parent
    m=json.loads(q.read_text())
    ident={k:m[k] for k in ['tag','dataset','offset','seed']}
    w=m['w'];end=m['end'];T=m['T'];n=end-w
    s=SimpleNamespace(w=w,end=end,T=T,offset=m['start'],cfg=m['cfg'],idle=np.array(m['idle']),beta=np.array(m['beta']),cap=np.array(m['cap']))
    scale=s.cfg.get('scale',1)
    allj=pd.read_parquet(p/'jobs.parquet')
    j=allj[allj.arrival>=w].copy()
    with np.load(p/'grid.npz') as grid:h={k:grid[k] for k in grid.files}
    with gzip.open(p/'rounds.jsonl.gz','rt') as r:rounds=[json.loads(x) for x in r]
    auction=SimpleNamespace(rounds=rounds,seed=m['seed'],c=m['params'])
    # T may extend beyond the accounting window to close contracts. Do not
    # mix extended physical occupation into a fixed-window ratio.
    cohort=clipped_window(j,end)
    e=perf(cohort)
    e.update(tradeaudit.audit(auction,cohort,p))
    assert j.calls.sum()==e['trade_calls']
    assert np.isclose(j.inquiry.sum(),j.calls.sum()*m['params']['auction_cost'])
    assert (j.settled<=T+1e-8).all()
    assert not (j.on_time & (j.arrival+j.actual>j.due+1e-7)).any()
    c=accounts(j,h,s)
    c['profit']=balance(c)
    est,extra,missing,running,notyet=lifecycle(j,allj,h,s)
    c['estimated_remaining']=est;c['actual_remaining']=extra
    for key,field,idx in [('customer','customer','owner'),('fines','fine','owner'),('sold','service','executor'),('bought','service','owner')]:
        c['final_'+key]=np.bincount(j[idx],j[field],minlength=4)
    c['lifecycle_profit']=c.final_customer+c.final_sold-c.final_bought-c.electricity-c.transfer-c.auction-c.final_fines-extra
    if missing:c['lifecycle_profit']=np.nan
    assert np.isclose(c.sold.sum(),c.bought.sum())
    assert np.isclose(c.final_sold.sum(),c.final_bought.sum())
    sl=slice(w,end)
    mw=h['mw'][sl]*scale; act=h['busy'][sl];pr=h['price'][sl];F=h['flow'][sl];limits=h['limits']
    gridtotal=h['load'][sl].sum(1)
    assert np.allclose((h['load'][sl]-h['base'][sl]).sum(1),mw.sum(1))
    assert np.allclose(h['gen'][sl].sum(1),gridtotal,atol=2e-5)
    assert np.allclose(occupation(allj,w,end),act)
    assert np.max(abs(F)-limits)<1e-5
    assert (act<=s.cap+1e-6).all()
    c['cards']=s.cap;c['idle_mw']=s.idle*scale;c['full_mw']=(s.idle+s.cap*s.beta)*scale
    c['mean_mw']=mw.mean(0);c['utilization']=act.sum(0)*100/(n*s.cap)
    c['meter_bill']=(mw*pr).sum(0)/scale
    c['operating_per_card']=c.profit/s.cap
    c['budget_margin_pct']=100*c.profit/c.customer.replace(0,np.nan)
    c=c.merge(pd.read_csv(p/'trade_centers.csv').drop(columns=['sold','bought']),on='dc',validate='one_to_one')
    c.to_csv(p/'centers.csv',index=False)
    incoming_h=s.cfg.get('duration',48)
    e.update(runtime=m['runtime_s'],window_h=n,replicas=scale,active_utilization=frac(act[:incoming_h].sum(),incoming_h*s.cap.sum()),
       utilization=frac(act.sum(),n*s.cap.sum()),energy=mw.sum(),peak=gridtotal.max(),swing=np.ptp(gridtotal),
       dc_peak=mw.sum(1).max(),dc_share_pct=frac(mw.sum(),gridtotal.sum()),meter_bill=(mw*pr).sum(),
       price_delta=np.abs(pr-h['rrp'][sl,None]).mean(),node_spread=np.ptp(pr,axis=1).mean(),price_std=pr.std(axis=0).mean(),
       line_pct=100*np.mean(abs(F)>=limits-1e-6),line_max_pct=100*np.max(abs(F)/limits),
       feeder_pct=100*np.mean(h['peaker'][sl]>1e-10) if 'peaker' in h else np.nan,
       peaker_mwh=h['peaker'][sl].sum() if 'peaker' in h else 0,emergency_mwh=h['emergency'][sl].sum() if 'emergency' in h else 0,
       profit=c.profit.mean(),total_profit=c.profit.sum(),life_profit=c.lifecycle_profit.mean(),
       estimated_remaining=est.sum(),actual_remaining=extra.sum(),missing_h=missing,running_end=running,unsettled_end=notyet,
       profit_per_card=div(c.profit.sum(),s.cap.sum()),profit_per_busy_h=div(c.profit.sum(),occupation(j,w,end).sum()),
       profit_per_completed=div(c.profit.sum(),j.success.sum()),profit_per_ref=div(c.profit.sum(),e['reference_h']),
       unit_delivery_cost=div(c.electricity.sum()+c.transfer.sum(),e['ontime_h']),
       unit_meter_cost=div((mw*pr).sum()/scale+c.transfer.sum(),e['ontime_h']),
       profit_margin_pct=frac(c.profit.sum(),c.customer.sum()),fleet_cards=scale*s.cap.sum(),fleet_orders=len(j)*scale,
       fleet_work=e['reference_h']*scale,fleet_profit=c.profit.sum()*scale,fleet_net_sales=scale*c.sold.sum(),
       fleet_electricity=c.electricity.sum()*scale,dual_roles=c.both.sum(),switches=c.switches.sum())
    for key in ['customer','sold','bought','transfer','auction','fines','electricity']:e[key]=c[key].sum()
    cohort['length']=pd.cut(cohort.actual,[0,1,6,24,72,np.inf],labels=['0_1','1_6','6_24','24_72','72plus'])
    slices=[]
    for by in ['tier','length']:
        for label,group in cohort.groupby(by,observed=True):slices.append(dict(stratum=by,label=str(label),**perf(group)))
    pd.DataFrame(slices).to_csv(p/'strata.csv',index=False)
    if s.cfg.get('diagnostic') in ('zero','unlimited'):
        e['demand_vs_capacity_pct']=frac(act.sum(),n*(107 if m['dataset']=='kestrel' else 25))
        for key in ['utilization','active_utilization','profit_per_card','fleet_cards']:e[key]=np.nan
        c[['cards','full_mw','utilization','operating_per_card']]=np.nan
        c.to_csv(p/'centers.csv',index=False)
    save(p/'metrics.json',{**ident,**e})
    return {**ident,**e}
def aggregate(stage,redo=False):
    base=ROOT/stage
    paths=sorted(base.glob('runs/*/*/*/ok.json'))
    work=[p for p in paths if redo or not (p.parent/'metrics.json').exists()]
    with ProcessPoolExecutor(int(os.environ.get("EVAL_WORKERS",12))) as pool:
        for _ in pool.map(score,work):pass
    rows=[]; others={f:[] for f in ['centers','strata','trade_flows','funnel']}
    for p in paths:
        e=json.loads((p.parent/'metrics.json').read_text()); rows.append(e)
        for f in others:others[f].append(pd.read_csv(p.parent/(f+'.csv')).assign(**{k:e[k] for k in ['dataset','offset','seed','tag']}))
    for key,v in others.items():pd.concat(v,ignore_index=True).to_parquet(base/(key+'.parquet'),index=False)
    a=pd.DataFrame(rows);a.to_csv(base/'runs.csv',index=False)
    print(stage,len(a),a[['tag','dataset','profit','coverage' if 'coverage' in a else 'ontime_work_pct','trade_competitive_pct','post_pct','trade_deal_n']].groupby(['tag','dataset']).mean().round(3).to_string(),flush=True)
if __name__=='__main__':
    for step in sys.argv[1:]:aggregate(step)
