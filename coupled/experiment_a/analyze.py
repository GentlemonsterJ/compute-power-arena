"""Offline referee and paired analysis. Only reads completed runs."""
from pathlib import Path
import argparse, hashlib, json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from arena_v82.diagnostics import audit_path, rounded

HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/'config.json').read_text())
KEY=['window','seed','target']
ALT=['own','prior','flat30','park']

def referee(b,h,cap,rival,count,retained,cost):
    value=rounded(b*h)
    win=(value<=rounded(cap))*np.where(value<rival,1.,np.where(value==rival,1./(1+count),0.))
    return win,win*(b*h*retained-cost)

def same_state(q,target,j,checked,ctx):
    u=q[q.dc==target-1].copy().set_index('job_id')
    if u.empty:return pd.DataFrame()
    assert not u.index.has_duplicates and np.isfinite(u[['shadow_'+s for s in ALT]].to_numpy()).all()
    assert u.n_own.le(u.evidence).all() and u.n_prior.eq(0).all()
    assert u.loc[u.n_own.eq(u.evidence),'shadow_own'].eq(u.loc[u.n_own.eq(u.evidence),'unit_price']).all()
    x=q[q.dc!=target-1].copy()
    x['gross']=rounded((x.hours*x.unit_price).to_numpy())
    low=x.groupby('job_id').gross.min()
    ties=x[x.gross.eq(x.job_id.map(low))].groupby('job_id').size()
    other=low.reindex(u.index,fill_value=np.inf).to_numpy()
    n=ties.reindex(u.index,fill_value=0).to_numpy()
    cap=j.set_index('job_id').loc[u.index].budget.to_numpy()
    h=u.hours.to_numpy()
    out=u[['time','start','hours','retention','forecast_cost','n_registered','evidence','n_own','observed_win']].copy()
    out['budget_offline']=cap
    out['rival_min_payment_offline']=np.where(np.isfinite(other),other,np.nan)
    out['tied_rivals_offline']=n
    for key in ['model']+ALT:
        b=u['unit_price' if key=='model' else 'shadow_'+key].to_numpy()
        win,ev=referee(b,h,cap,other,n,u.retention.to_numpy(),u.forecast_cost.to_numpy())
        out['price_'+key]=b
        out['p_'+key]=win
        out['ev_'+key]=ev
    original=checked[checked.dc.eq(target)].set_index('job_id').loc[u.index]
    np.testing.assert_allclose(out.ev_model,original.ev,rtol=0,atol=1e-8)
    np.testing.assert_allclose(out.p_model,original.draw_p,rtol=0,atol=1e-10)
    return out.reset_index().assign(**ctx)

def read(path):
    z=json.loads(path.read_text())
    m=z['metrics']
    ctx={k:m[k] for k in KEY}
    label=m['arm'].removeprefix('F_')
    t=m['target']
    root=path.parent
    assert z['source']==TRACE and z['cert']['verified'] and z['cert']['audit8']['verified']
    assert len(z['checksums'])==12
    for k,d in z['checksums'].items():
        assert hashlib.sha256((root/k).read_bytes()).hexdigest()==d
    a,orders,bids=audit_path(root)
    q=pd.read_parquet(root/'quotes.parquet',use_threads=False)
    q=q[q.public].copy()
    assert q.start.eq(q.ref_start).all()
    j=pd.read_parquet(root/'jobs.parquet',use_threads=False)
    assert j.job_id.is_unique
    pub=j[j.public].copy()
    win=q[q.observed_win.eq(True)].set_index('job_id')
    assert len(win)==len(pub[pub.owner>=0])==m['awarded']
    np.testing.assert_array_equal(win.start,pub.set_index('job_id').loc[win.index].start)
    cent=z['centers'][t-1]
    assert cent['dc']==t
    n=cent['public_bids']
    c={**ctx,'method':label,'profit':cent['profit'],'wins':cent['public_n'],'quotes':n,
       'mean_bid':m['mean_bid'],'win_pct':cent['public_n']*100/n if n else np.nan,
       'public_margin':cent['public_margin'],'public_rev':cent['public_rev'],
       'public_fine':cent['public_fine'],'public_electricity':cent['public_electricity'],
       'other_net':cent['profit']-cent['public_margin'],'local_fine':cent['fines']-cent['public_fine'],
       'other_electricity':cent['electricity']-cent['public_electricity'],
       'peer_net':cent['sold']-cent['bought']+cent['credit_in']-cent['credit_out'],
       'other_cost':cent['auction']+cent['transfer'],'local_rev':cent['local_rev'],
       'electricity':cent['electricity'],'fines':cent['fines'],'rival_profit':m['rival_profit'],
       'sys_coverage':m['coverage'],'sys_ontime':m['ontime'],'sys_gpu_util':m['gpu_util'],
       'sys_peak':m['peak'],'sys_unit_cost':m['delivery_cost'],'sys_overload':m['planned_overload'],
       'sys_multi_pct':m['multi_pct'],'sys_public':m['public_n'],'sys_bids':len(q),
       'sys_awards':m['awarded'],'max_cash_error':z['cert']['audit8']['max_cash_error_aud'],
       'max_gpu_h_error':z['cert']['audit8']['max_gpu_h_error'],'max_balance_error':z['cert']['audit8']['max_balance_error_mw']}
    assert abs(c['other_net']-(c['local_rev']-c['local_fine']-c['other_electricity']+c['peer_net']-c['other_cost']))<1e-7
    shadow=same_state(q,t,pub,bids,ctx) if label=='model' else pd.DataFrame()
    return c,[dict(**row,method=label) for row in z['centers']],shadow

def intervals(paths):
    measures=['profit','wins','quotes','public_margin','other_net','public_rev','public_fine','public_electricity','local_fine','other_electricity','peer_net','other_cost','rival_profit','sys_coverage','sys_ontime','sys_gpu_util','sys_multi_pct']
    assert not paths.duplicated(KEY+['method']).any()
    df=paths.set_index(KEY+['method'])[measures]
    base=df.xs('model',level='method')
    deltas=[]
    for label in CFG['arms'][1:]:
        delta=base-df.xs(label,level='method')
        assert delta.notna().all().all()
        deltas.append(delta.reset_index().assign(versus=label))
    diffs=pd.concat(deltas,ignore_index=True)
    agg=diffs.groupby(['window','versus','seed'])[measures].mean().reset_index()
    grouped=agg.groupby(['window','versus'])
    rows=[]
    for (w,v),g in grouped:
        assert len(g)==5
        for name in measures:
            delta=g[name]
            half=delta.std()*2.7764451051977987/np.sqrt(5)
            rows.append(dict(window=w,versus=v,metric=name,mean=delta.mean(),low=delta.mean()-half,high=delta.mean()+half,
                positive=int((delta>1.e-8).sum()),negative=int((delta< -1.e-8).sum()),equal=int((delta.abs()<=1.e-8).sum())))
    return diffs,agg,pd.DataFrame(rows)

def summarize(x,base):
    stats=[]
    for name in ALT:
        z=x[KEY+['job_id']].copy()
        z['changed']=(x.price_model!=x['price_'+name]).astype(int)
        z['prob_changed']=(abs(x.p_model-x['p_'+name])>1e-9).astype(int)
        z['ev_gain']=x.ev_model-x['ev_'+name]
        z['better']=(z.ev_gain>1e-8).astype(int)
        z['worse']=(z.ev_gain< -1e-8).astype(int)
        z['expensive']=(z.ev_gain.abs()>=.1-1e-8).astype(int)
        z['count']=1
        group=z.drop(columns='job_id').groupby(KEY).sum().reindex(base,fill_value=0)
        stats.append(group.reset_index().assign(versus=name))
    totals=pd.concat(stats,ignore_index=True)
    pool=totals.groupby(['window','versus']).sum(numeric_only=True).drop(columns=['seed','target'])
    for k in ['changed','prob_changed','better','worse','expensive']:
        pool[k+'_pct']=100*pool[k]/pool['count'].replace(0,np.nan)
    pool['mean_gain_per_bid']=pool.ev_gain/pool['count'].replace(0,np.nan)
    return totals,pool.reset_index()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--workers',type=int,default=6)
    args=p.parse_args()
    paths=sorted((HERE/'runs'/('smoke' if args.smoke else 'main')).glob('*/*/mixed/*/ok.json'))
    assert len(paths)==(14 if args.smoke else 560),len(paths)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records=list(pool.map(read,paths))
    df=pd.DataFrame([item[0] for item in records]).sort_values(KEY+['method'])
    centers=pd.DataFrame([c for item in records for c in item[1]])
    x=pd.concat([item[2] for item in records if not item[2].empty],ignore_index=True)
    by_path,summary=summarize(x,df[df.method.eq('model')].set_index(KEY).index)
    assert df[df.method.eq('model')].quotes.sum()==len(x)
    assert df.groupby(KEY).method.apply(lambda s:set(s)==set(CFG['arms'])).all()
    assert df.groupby(KEY).local_rev.nunique().eq(1).all()
    print('verified',len(df),'trajectories',df.sys_public.sum(),'public rounds',df.sys_bids.sum(),'bids',len(x),'focal shadows')
    if args.smoke:return
    assert df.groupby(['window','seed','method']).target.apply(lambda s:sorted(s)==[1,2,3,4]).all()
    assert df.groupby('window').seed.apply(lambda s:set(s)==set(CFG['seeds'])).all()
    out=HERE/'results';out.mkdir(exist_ok=True)
    for key,item in [('paths',df),('centers',centers),('one_step_paths',by_path),('one_step',summary)]:
        item.to_csv(out/(key+'.csv'),index=False)
    x.to_parquet(out/'one_step_orders.parquet',index=False,compression='zstd')
    seeds=df.drop(columns='target').groupby(['window','method','seed']).mean(numeric_only=True).reset_index()
    seeds.to_csv(out/'seeds.csv',index=False)
    avg=seeds.drop(columns='seed').groupby(['window','method']).mean(numeric_only=True).reset_index()
    avg.to_csv(out/'means.csv',index=False)
    diff,agg,ci=intervals(df)
    diff.to_csv(out/'diff_paths.csv',index=False)
    agg.to_csv(out/'diff_seeds.csv',index=False)
    ci.to_csv(out/'paired_ci.csv',index=False)
    print(avg.pivot(index='method',columns='window',values='profit').round(3).to_string())
    print(ci[ci.metric.eq('profit')].round(3).to_string(index=False))
    print(summary[summary.versus.eq('own')].round(4).to_string(index=False))

if __name__=='__main__':
    TRACE=json.loads((HERE/'smoke_pass.json').read_text())['trace']
    main()
