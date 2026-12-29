"""Post-simulation statistics. Never called by either solver."""
import json
import numpy as np
import pandas as pd
from run import paths,ROOT,folder,ident
from gather import out
from planner import AD
K=['dataset','offset','seed','method']
G=['dataset','offset','method']
u,v=np.triu_indices(4,1)
N=168
def divide(a,b):
    return a/b if b else np.nan
def read(t):
    f=folder(ROOT/'runs',t)
    return f,json.loads((f/'done.json').read_text())
def add_meta(df,t):
    for k,x in list(ident(t).items())[::-1]:df.insert(0,k,x)
    return df
def meters(t,f):
    with np.load(f/'meter.npz') as z:
        p=z['meter_mw'];price=z['price'];r=z['ratio'];a=z['actual_ratio'];b=z['external']
        h=np.arange(len(p))
        m=dict(round=h//4+1,quarter=h%4+1,background_mw=z['base'],nsw1_mw=b[:,0],rrp=b[:,1],
               dc_mw=p.sum(1),backup_mw=z['backup'],purchased_mw=z['utility'],max_gross_pct=100*r.max(1),
               max_actual_pct=100*a.max(1),min_v_pu=z['voltage'].min(1),electricity=(price*p).sum(1)/4)
        for i in range(4):
            m['mw_dc'+str(i+1)]=p[:,i]
            m['price_dc'+str(i+1)]=price[:,i]
        return add_meta(pd.DataFrame(m),t)
def bilateral(t,f,j):
    with np.load(f/'plans.npz') as p:
        credit=p['w'][:,0]
        qty=p['assigned'][:,u,v]-p['assigned'][:,v,u]
        pr=p['price'][:,0]
    d=pd.DataFrame(dict(round=np.repeat(np.arange(1,N+1),6),i=np.tile(u+1,N),j=np.tile(v+1,N),
                        plan_h=credit.ravel(),price=np.where(abs(credit)>1e-8,pr,np.nan).ravel(),assigned_h=qty.ravel()))
    sel=j[j.outsourced].copy()
    sel['round']=np.floor(sel.arrival).astype(int)+1
    sel['i']=sel[['owner','executor']].min(axis=1)
    sel['j']=sel[['owner','executor']].max(axis=1)
    sel['delivered']=sel.status!='terminated'
    sel['executed_h']=sel.end-sel.start
    sel['ontime']=sel.status=='on_time'
    g=sel.groupby(['round','i','j']).agg(trades=('owner','size'),delivered=('delivered','sum'),ontime=('ontime','sum'),
        estimated=('est','sum'),executed_h=('executed_h','sum'),contract_h=('contract','sum'),paid=('payment','sum')).reset_index()
    d=d.merge(g,how='left',on=['round','i','j'])
    for col in g.columns[3:]:
        d[col]=d[col].fillna(0)
        if col in ('trades','delivered','ontime'):d[col]=d[col].astype(int)
    assert np.allclose(d.estimated,abs(d.assigned_h))
    assert np.allclose(d.paid.sum(),j.payment.sum())
    return add_meta(d.drop(columns='estimated'),t)
def history(t,f,r):
    z=np.load(f/'iterations.npz')['hist']
    nd=t[-1]=='NDANE'
    names='round outer inner delta_mw branch_excess voltage_excess Wmax Mmax' if nd else 'round outer inner delta_mw primal dual price_gap admm_ok quantity_error'
    h=pd.DataFrame(z,columns=names.split())
    for k in ['round','outer','inner']:h[k]=h[k].astype(int)
    last=h.drop_duplicates('round',keep='last').copy()
    last['converged']=r.converged.to_numpy().astype(int)
    last['failure']=''
    if nd:
        last.loc[last.converged==0,'failure']='GS_limit'
    else:
        last.loc[last.delta_mw>AD['outer_tol_MW'],'failure']='outer_limit'
        last.loc[last['round'].isin(h.loc[h.admm_ok==0,'round']),'failure']='ADMM_limit'
    assert ((last.failure=='')==(last.converged==1)).all()
    return add_meta(h,t),add_meta(last[last.converged==0].copy(),t)
def frame(t,f,info,r,j,me):
    w=r.iloc[:N]
    s=j[j.outsourced]
    ref=j.actual.sum()
    np.testing.assert_allclose(r.electricity.sum(),me.electricity.sum())
    assert len(j)==r.arrivals.sum() and w.trades.sum()==len(s)
    assert np.allclose(r.ontime_h.sum(),j.loc[j.status=='on_time','actual'].sum())
    cap=sum(info['cap'])
    res=dict(**ident(t),jobs=len(j),cards=cap,ref_h=ref,pressure_pct=100*ref/(cap*N),
           profit=r.profit.sum()/4,window_profit=w.profit.sum()/4,tail_profit=r.iloc[N:].profit.sum()/4,
           cost=divide(r.electricity.sum()+r.transfer.sum(),r.ontime_h.sum()),coverage=100*r.ontime_h.sum()/ref,
           ontime_pct=100*r.ontime.sum()/len(j),peak_mw=r.peak_mw.max(),dc_peak_mw=r.dc_peak_mw.max(),
           plan_over_pct=w.plan_over_pct.mean(),actual_over_pct=r.actual_over_pct.mean(),
           plan_over_rounds=(w.plan_over_pct>0).sum(),price_spread=w.price_spread.mean(),
           spread_rounds=(w.price_spread>1e-6).sum(),backup_mwh=r.backup_mwh.sum(),
           trades=len(s),trade_rounds=(w.trades>0).sum(),plan_rounds=(w.plan_trade_h>1e-8).sum(),
           delivered_trades=(s.status!='terminated').sum(),ontime_trades=(s.status=='on_time').sum(),
           plan_h=w.plan_trade_h.sum(),assigned_h=w.assigned_h.sum(),executed_h=(s.end-s.start).sum(),
           deferred=w.deferred.sum(),util_pct=w.util_pct.mean(),backlog=w.backlog.mean(),max_backlog=w.backlog.max(),
           ontime=r.ontime.sum(),terminated=r.failed.sum(),never_started=j.start.isna().sum(),
           revenue=r.revenue.sum(),energy_mwh=r.energy_mwh.sum(),electricity=r.electricity.sum(),fines=r.fines.sum(),
           sold=r.sold.sum(),transfer=r.transfer.sum(),converged=int(w.converged.sum()),conv_pct=w.converged.mean()*100,
           solver_s=w.solver_s.sum(),inner=w.inner.sum(),outer=w.outer.sum(),
           max_gap=w.gap.max(),zero_wait_pct=100*j.loc[j.actual+j.arrival<=j.due,'actual'].sum()/ref)
    with np.load(f/'plans.npz') as z:
        req=z['request'][:,0]
        spare=np.maximum(0,np.asarray(info['cap'])-z['book'][:,0]-req)
        res.update(spare_rounds=(spare.max(1)>1e-8).sum(),shiftable_rounds=(z['flex'][:,0].max(1)>1e-8).sum(),
                   active_rounds=((w.planned_shift_h>1e-8)|(w.plan_trade_h>1e-8)).sum())
    return res
def main():
    records=[];events=[];errors=[];qs=[];edges=[];outs=[];jobs=[];data=pd.read_csv(out/'rounds.csv').groupby(K,sort=False)
    for t in paths():
        f,info=read(t)
        r=data.get_group(t)
        j=pd.read_parquet(f/'jobs.parquet').query('arrival>=0').copy()
        j['arrival_round']=np.floor(j.arrival).astype(int)+1
        j['settle_round']=np.floor(j.settled).astype(int)+1
        m=meters(t,f)
        qs.append(m)
        records.append(frame(t,f,info,r,j,m))
        if t[-1]=='P2P-CSM':edges.append(bilateral(t,f,j))
        h,e=history(t,f,r.iloc[:N])
        outs.append(h)
        if len(e):errors.append(e)
        jobs.append(add_meta(j,t))
    pd.concat(qs).to_parquet(out/'quarters.parquet',index=False)
    pd.concat(edges).to_csv(out/'edges.csv',index=False)
    pd.concat(outs).to_parquet(out/'outer.parquet',index=False)
    pd.concat(errors).to_csv(out/'nonconverged.csv',index=False)
    jj=pd.concat(jobs,ignore_index=True)
    jj.to_parquet(out/'jobs.parquet',index=False)
    jj[jj.outsourced].to_csv(out/'trades.csv',index=False)
    a=pd.DataFrame(records)
    a.to_csv(out/'per_run.csv',index=False)
    b=a.drop(columns='seed').groupby(G,sort=False).agg(['mean','std'])
    b.columns=['_'.join(c) for c in b.columns]
    b.to_csv(out/'windows.csv')
    p=[]
    for (ds,o),g in a.groupby(['dataset','offset'],sort=False):
        for left,right in [('NDANE','P2P-Local'),('P2P-CSM','P2P-Local'),('P2P-CSM','NDANE')]:
            def split(m):
                return g[g.method==m].set_index('seed').drop(columns=G).sort_index()
            delta=split(left)-split(right)
            assert len(delta)==5
            for key,d in delta.items():
                diff=d.mean();sd=d.std();width=2.7764451052*sd/np.sqrt(5)
                p.append(dict(dataset=ds,offset=o,left=left,right=right,metric=key,delta=diff,std=sd,lo=diff-width,hi=diff+width,**{f'seed{i}':z for i,z in d.items()}))
    pd.DataFrame(p).to_csv(out/'paired.csv',index=False)
    centers=pd.read_csv(out/'centers.csv')
    c=centers.groupby(K+['dc'])[['arrivals','sent','received','started','ontime','failed','revenue','sold','bought','fines','electricity','transfer','profit','busy_h']].sum()
    c['util_test_pct']=centers[centers.phase=='test'].groupby(K+['dc']).util_pct.mean()
    c.to_csv(out/'per_center.csv')
    print(a.drop(columns='seed').groupby(G,sort=False).mean()[['profit','window_profit','tail_profit','cost','coverage','ontime_pct','plan_over_pct','peak_mw','trades','delivered_trades','trade_rounds','plan_rounds','deferred','util_pct','converged','active_rounds','spare_rounds','shiftable_rounds']].round(4).to_string())
if __name__=='__main__':main()
