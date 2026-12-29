"""Offline only. Check pairing and cash from disk; open sealed prices here, never in a policy."""
from pathlib import Path
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
import json, argparse
import numpy as np
import pandas as pd
from .demand import CONFIG, PRICES, ACCEPT, chance, prior
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
F=['profit','delivery_cost','coverage','gpu_util','peak','planned_overload','ontime','public_margin','electricity','multi_pct','served_pct','mean_bid','awarded','fines','public_n','public_ties','public_bids','win_hat','win_seen','brier','focal_profit','rival_profit']
K=['window','arm','seed','opp','target']
def read(p):return json.loads(p.read_text())
def save(t,name):
    t.to_csv(OUT/(name+'.csv'),index=False)
    return t
def par(p,table,cols=None):
    return pd.read_parquet(p/(table+'.parquet'),columns=cols,use_threads=False)
def ratio(x,y): return np.nan if y==0 else 100*x/y
def cert(p):
    z=read(p/'ok.json')
    a=z['cert']
    assert a['verified'] and a['audit8']['verified'] and z['hours']==168
    for f,h in z['source'].items():assert sha256((ROOT/f).read_bytes()).hexdigest()==h,f
    m=z['metrics']
    if m['arm']=='v7_fp':assert z['parity']
    return dict(**m,**a['audit8'],folder=str(p.relative_to(ROOT)),elapsed=z['seconds']),z['centers']

def gather(suite):
    paths=sorted(p.parent for p in (ROOT/'runs'/suite).glob('*/*/*/*/ok.json'))
    expect={'main':160,'mixed':320,'switch':1280}[suite]
    assert len(paths)==expect,(suite,len(paths),expect)
    with ThreadPoolExecutor(max_workers=8) as ex: rows=list(ex.map(cert,paths))
    a=pd.DataFrame([z for z,w in rows])
    assert (a.measured_after_pct==0).all() and not a.duplicated(K).any()
    assert set(a.seed.unique())==set(CONFIG['seeds'])
    assert (a.groupby(['window','seed'])[['layout','jobs','reference_h','budget','public_n','public_h']].nunique()==1).all().all()
    ss=pd.DataFrame([d for z,w in rows for d in w])
    save(ss,suite+'_centers')
    save(a,suite+'_paths')
    z=a.groupby(['window','arm','opp','seed'])[F].mean().reset_index()
    assert (a.groupby(['window','arm','opp','seed']).size()==(1 if suite=='main' else 4)).all()
    save(z,suite+'_seeds')
    g=z.groupby(['window','arm','opp'])[F]
    t=save(g.mean().reset_index(),suite+'_means')
    save(g.std().reset_index(),suite+'_sd')
    print(suite,len(a),round(a.elapsed.sum(),1),'CPU worker seconds incl I/O',flush=True)
    return a,z,t

def interval(z,labels,fields):
    rows=[]
    for k,g in z.groupby(labels):
        assert len(g)==5 and g.seed.nunique()==5
        if not isinstance(k,tuple):k=(k,)
        meta=dict(zip(labels,k))
        for name in fields:
            v=g[name].dropna()
            d=2.7764451051977987*v.std()/np.sqrt(5) if len(v)==5 else np.nan
            rows.append(dict(**meta,metric=name,n=len(v),mean=v.mean(),sd=v.std(),low=v.mean()-d,high=v.mean()+d))
    return pd.DataFrame(rows)
def paired(z,arms,suite):
    idx=['window','opp','seed']
    data=[]
    for a,b in arms:
        x=z[z.arm.eq(a)].set_index(idx)[F].sort_index()
        y=z[z.arm.eq(b)].set_index(idx)[F].sort_index()
        assert len(x)>0 and x.index.equals(y.index)
        data.append((x-y).reset_index().assign(contrast=a+' - '+b))
    p=pd.concat(data,ignore_index=True)
    save(p,suite+'_diff')
    return save(interval(p,['window','opp','contrast'],F),suite+'_ci')

def direct(row):
    path=ROOT/row.folder
    m=dict(window=row.window,arm=row.arm,seed=row.seed)
    q=par(path,'quotes').query('public').copy()
    o=par(path,'orders').query('owner==-1')
    assert len(q)==row.public_bids
    d=par(path,'grid').query('0<=q<672')
    prices=d[['price'+str(k) for k in range(1,5)]].to_numpy()
    gap=np.ptp(prices,axis=1)
    metrics=dict(**m,site_spread=np.mean(gap),distinct_pct=100*(gap>1e-6).mean(),
        tie_multi_pct=ratio(row.public_ties,((o.valid>=2)&o.decision.eq('awarded')).sum()),
        eligible=len(q),mean_premium=(prices-d.base_price.to_numpy()[:,None]).mean())
    q4=q[q.n_registered.eq(4)]
    if row.arm!='v7_fp' and len(q4):
        metrics.update(n4=len(q4)//4,expected4=q4.groupby('job_id').win_p.sum().mean(),actual4=q4.groupby('job_id').observed_win.sum().mean())
    if row.arm!='joint':return metrics,None,None
    h=par(ROOT/row.folder.replace('/joint','/network'),'jobs').query('public').set_index('job_id')
    j=par(path,'jobs').query('public').set_index('job_id').loc[h.index]
    b=par(ROOT/row.folder.replace('/joint','/network'),'quotes').query('public')
    ids=['job_id','dc']
    pair=q.merge(b,on=ids,suffixes=('_j','_n'),validate='one_to_one')
    metrics.update(full_winner_pct=100*(j.owner!=h.owner).mean(),common=len(pair),
            full_entry_pct=ratio(len(q)+len(b)-2*len(pair),4*len(j)),
            full_price_pct=100*pair.unit_price_j.ne(pair.unit_price_n).mean(),
            full_start_pct=100*pair.start_j.sub(pair.start_n).abs().gt(1e-7).mean())
    passed=q.blind_pass.astype(bool)
    q['changed_price']=~passed & q.unit_price.ne(q.blind_price)
    q['changed_start']=~passed & (q.start-q.blind_start).abs().gt(1.e-7)
    q['changed']=q.changed_start|q.changed_price|passed
    same=q[~passed]
    q['no_hist_price']=np.nan
    # Counterfactual pricing at the exact same schedule cost. Undo only
    # the probability distribution and keep all feasible start times.
    prob=np.array([json.loads(a) for a in q.price_prob])
    if len(q):
        baseline=np.stack([chance(prior(k-1),k-1) if k>1 else ACCEPT for k in q.n_registered.astype(int)])
        values=np.stack([json.loads(a) for a in q.value_curve])
        best=values.argmax(axis=1)
        assert np.max(np.abs(values.max(axis=1)-q.est_value))<1e-6
        prev=values/np.maximum(1.e-10,prob)*baseline
        q['no_hist_price']=PRICES[prev.argmax(axis=1)]
    metrics.update(step_n=len(q),step_pass=int(passed.sum()),step_bid_n=len(same),
         step_price_pct=100*same.changed_price.mean(),step_price=int(q.changed_price.sum()),
         step_start_pct=100*same.changed_start.mean(),step_start=int(q.changed_start.sum()),
         step_any_pct=100*q.changed.mean(),step_any=int(q.changed.sum()),step_gain=q.power_gain.sum(),
         step_gt_cent=int((q.power_gain>.01).sum()),step_gt_10cent=int((q.power_gain>.1).sum()),
         step_gt_dollar=int((q.power_gain>1).sum()),mean_mad=q.signal_mad.mean(),
         step_history_pct=100*q.no_hist_price.ne(q.unit_price).mean())
    trace=q[['job_id','dc','time','n_registered','unit_price','start','blind_pass','blind_price','blind_start','changed_price','changed_start','power_gain','signal_mad','no_hist_price','win_p','observed_win','fast_weight','weight_after','won_sample','unsettled','forecast_energy','existing_bill_effect']].assign(**m)
    return metrics,trace,q.groupby('unit_price').size().rename('bids').reset_index().assign(**m)

def switch_pair(pair):
    r,s=pair
    i=r.target-1
    a,b=ROOT/r.folder,ROOT/s.folder
    def split(t,idx):
        return t[t.time<84].reset_index(drop=True),t[t.time>=84].set_index(idx)
    key=['job_id','dc']
    pa,qa=split(par(a,'quotes').query('public'),key)
    pb,qb=split(par(b,'quotes').query('public'),key)
    cols=['job_id','dc','unit_price','start','time','roster','n_registered','hours','forecast_cost','retention']
    assert pa[cols].equals(pb[cols])
    g,h=par(a,'grid'),par(b,'grid')
    assert g[g.q<336].equals(h[h.q<336])
    ja,jb=par(a,'jobs').query('public'),par(b,'jobs').query('public')
    assert ja[ja.arrival<84][['job_id','owner','unit_price']].equals(jb[jb.arrival<84][['job_id','owner','unit_price']])
    x=ja[ja.arrival>=84].set_index('job_id')
    y=jb[jb.arrival>=84].set_index('job_id').loc[x.index]
    q=qa.reset_index().query('dc==@i').set_index('job_id')
    z=qb.reset_index().query('dc==@i').set_index('job_id')
    common=q.index.intersection(z.index)
    pc=q.loc[common].unit_price
    pz=z.loc[common].unit_price
    rival=x[(x.owner>=0)&(x.owner!=i)]
    signal=rival.arrival.min()
    expected=.6 if r.opp=='up' else .3
    assert np.allclose(rival.unit_price,expected)
    after=q[q.time>signal]
    return dict(window=r.window,seed=r.seed,arm=r.arm,opp=r.opp,target=r.target,
        post=len(x),bidcount=len(q),both=len(common),entry_diff=len(q.index.symmetric_difference(z.index)),
        changed=int((pc!=pz).sum()),time_diff=int(((q.loc[common].start-z.loc[common].start).abs()>1e-7).sum()),
        winner_diff=int((x.owner!=y.owner).sum()),price_delta=(pc-pz).sum(),signal_h=signal-84,
        focal_profit=r.focal_profit-s.focal_profit,others=r.rival_profit-s.rival_profit,coverage=r.coverage-s.coverage,
        new_seen=len(after),first_action_h=after.time.min()-84,pre_identical=True)

def report(suite):
    a,z,t=gather(suite)
    pairs=[('joint','network'),('joint','adaptive'),('joint','prior'),('network','adaptive')]
    if suite=='main':
        arms=CONFIG['arms']
        pairs+=list(zip(arms[2:],arms[1:-1]))+[('joint','v7_fp'),('adaptive','prior')]
        with ThreadPoolExecutor(max_workers=5) as pool: rec=list(pool.map(direct,a.itertuples()))
        h=save(pd.DataFrame([x[0] for x in rec]),'direct')
        save(h.groupby(['window','arm']).mean(numeric_only=True).reset_index(),'direct_means')
        save(pd.concat([r for _,r,_ in rec if r is not None],ignore_index=True),'public_probes')
        save(pd.concat([r for _,_,r in rec if r is not None],ignore_index=True),'bids')
    if suite=='switch':
        idx=['window','seed','target','arm','opp']
        keys={(s.window,s.seed,s.target,s.arm,s.opp):s for s in a.itertuples()}
        paired_runs=[(s,keys[(s.window,s.seed,s.target,s.arm,{'up':'low','down':'high'}[s.opp])]) for s in keys.values() if s.opp in ('up','down')]
        with ThreadPoolExecutor(max_workers=7) as pool: df=save(pd.DataFrame(list(pool.map(switch_pair,paired_runs))),'shock_details')
        h=df.groupby(['window','seed','arm','opp']).mean(numeric_only=True).reset_index()
        for dest,src,den in [('entry_pct','entry_diff','post'),('winner_pct','winner_diff','post'),('changed_pct','changed','both'),('time_pct','time_diff','both')]:h[dest]=100*h[src]/h[den]
        h['mean_change']=h.price_delta/h.both
        save(h,'shock_seeds')
        save(h.groupby(['window','arm','opp']).mean(numeric_only=True).reset_index(),'shock_means')
        save(interval(h,['window','arm','opp'],['focal_profit','others','coverage','changed_pct','mean_change','time_pct','winner_pct']),'shock_ci')
    paired(z,list(dict.fromkeys(pairs)),suite)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('suites',nargs='*',default=['main','mixed','switch'])
    for suite in parser.parse_args().suites:report(suite)
