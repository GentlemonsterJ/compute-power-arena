"""Paired offline checks. Never imported by the environment or agents."""
import json,argparse
from pathlib import Path
import pandas as pd,numpy as np
from .results import BASE,read,METHODS,HEAD,pct
from concurrent.futures import ThreadPoolExecutor
def pathstats(ab):
    a,b=ab
    ma,dc=read(a/'metrics.json')
    mb,db=read(b/'metrics.json')
    def load(p,k):return pd.read_parquet(p/(k+'.parquet'))
    def jobs(d):
        j=load(d,'jobs').query('arrival>=0').set_index('job_id')
        assert j.index.is_unique
        return j
    i,j=jobs(a),jobs(b)
    pd.testing.assert_frame_equal(i[['arrival','actual','frozen_owner','est','due','hard','contract','public','budget']],
                    j[['arrival','actual','frozen_owner','est','due','hard','contract','public','budget']],check_exact=True)
    pub=i.public
    loc=~pub
    x,y=load(a,'grid').query('0<=q<672'),load(b,'grid').query('0<=q<672')
    cols=['price1','price2','price3','price4']
    both=(i.start.notna()&j.start.notna())
    hw=sum(z['gpus'] for z in dc)
    k=dict(window=ma['window'],seed=ma['seed'],layout=ma['layout'],arm=ma['arm'])
    t=dict(**k,hardware=hw,orders=len(i),public=pub.sum(),reference=i.actual.sum(),available_h=hw*168,
        demand_pct=pct(i.actual.sum(),hw*168),estimate_pct=pct(i.est.sum(),i.actual.sum()),
        zero_wait_pct=pct(i.actual[i.actual+i.arrival<=i.due].sum(),i.actual.sum()),
        changed_winner_pct=100*(i[pub].owner!=j[pub].owner).mean(),
        arrived_both=both.sum(),start_changed_pct=pct(((i.start-j.start).abs().gt(1.e-8)&both).sum(),both.sum()),
        executor_changed_pct=pct(((i.executor!=j.executor)&both).sum(),both.sum()),
        local_ask_changed_pct=100*(i[loc].asked!=j[loc].asked).mean(),
        power_difference_mwh=.25*np.abs(x.dc_mw.values-y.dc_mw.values).sum(),
        price_change_abs=np.abs(x[cols].values-y[cols].values).mean(),
        price_a_spread_pct=100*np.mean(np.ptp(x[cols].values,axis=1)>1.e-7),
        price_b_spread_pct=100*np.mean(np.ptp(y[cols].values,axis=1)>1.e-7),
        population_gain=mb['profit']-ma['profit'],public_delta=(mb['public_margin']-ma['public_margin'])/4,
        public_bids_delta=mb['public_bids']-ma['public_bids'],trades_delta=mb['trades']-ma['trades'])
    t['other_delta']=t['population_gain']-t['public_delta']
    decisions=[]
    for phase,p in [('A',a),('B',b)]:
        q=load(p,'quotes').query('public')
        f=load(p,'feedback').query('public')
        assert len(q)==len(f)
        mode=q.unit_price.value_counts()
        p0=load(p,'prebid')
        assert len(p0)==pub.sum()*4
        decisions.append(dict(**k,phase=phase,quotes=len(q),modal_price=mode.index[0] if len(mode) else np.nan,
            mode_count=mode.iloc[0] if len(mode) else 0,fixed_count=q.unit_price.eq(.3).sum(),neg_forecast=int(q.expected_margin.lt(0).sum()) if len(q) else 0,
            win_loss=int((f.reward<0).sum()),winner_count=int(f.won.sum()),no_slot=int(p0.reason.eq('no_slot').sum()),
            nonpositive_retention=int(p0.reason.eq('nonpositive_retention').sum()),too_costly=int(p0.reason.eq('too_costly').sum()),
            pass_or_quota=int(p0.reason.isin(['policy_pass','reserve_or_quota']).sum()),screened=len(p0)))
    if k['arm']=='llm':
        c=BASE/'controls/fixed'/a.relative_to(BASE/'runs/A').parent/'constant030'
        f=read(c/'metrics.json')[0]
        p,q=read(a/'verified.json'),read(c/'verified.json')
        t.update(fixed_profit=f['profit'],llm_minus_fixed=ma['profit']-f['profit'],
                 fixed_equal_jobs=p['hashes']['jobs.parquet']==q['hashes']['jobs.parquet'],
                 fixed_equal_bids=p['hashes']['bids.parquet']==q['hashes']['bids.parquet'],
                 fixed_equal_ledger=p['hashes']['ledger.parquet']==q['hashes']['ledger.parquet'])
    return t,decisions
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--preview',action='store_true')
    args=p.parse_args()
    out=BASE/('preview' if args.preview else 'results')
    out.mkdir(exist_ok=True)
    matched=[]
    for path in sorted((BASE/'runs/B').glob('*/*/*/*/verified.json')):
        b=path.parent
        a=BASE/'runs/A'/b.relative_to(BASE/'runs/B')
        if (a/'verified.json').is_file():matched.append((a,b))
    if not args.preview:assert len(matched)==140
    with ThreadPoolExecutor(max_workers=5) as pool:
        results=list(pool.map(pathstats,matched))
    z=pd.DataFrame([t for t,actions in results])
    z.to_csv(out/'ab_decisions.csv',index=False)
    z.drop(columns=['seed']).groupby(['window','arm']).mean(numeric_only=True).to_csv(out/'ab_decisions_means.csv')
    tab=pd.DataFrame([row for t,actions in results for row in actions])
    tab.to_csv(out/'bid_behavior.csv',index=False)
    q=tab.groupby(['phase','window','arm']).sum(numeric_only=True).drop(columns=['seed','modal_price'])
    q['no_slot_pct']=100*q.no_slot/q.screened
    q['negative_expected_pct']=100*q.neg_forecast/q.quotes
    q['loss_when_won_pct']=100*q.win_loss/q.winner_count
    q.to_csv(out/'bid_behavior_summary.csv')
    print(z.groupby('window')[['hardware','orders','public','reference','demand_pct','estimate_pct','zero_wait_pct']].mean())
    print(q.reset_index().query('arm=="llm"')[['phase','window','quotes','fixed_count']])
    print('Reference comparison',z[z.arm=='llm'].filter(regex='fixed').sum())
