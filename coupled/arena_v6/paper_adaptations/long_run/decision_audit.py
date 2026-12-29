"""Offline only. Read the paired experiment, never change policies, bids or existing archives."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
FP = PROJECT/'half_pricing/results/full'
OUT = HERE/'decision_checks'
LONG = HERE/'results'
S = json.loads((PROJECT.parent/'benchmark_v2/configs/services.json').read_text())
PLAN = pd.read_csv(HERE.parent/'evaluation_plan.csv')
PRIOR = 'cards_27_28_28_28'
KEY = ['job_id','dc']

def inspect(p):
    sub = Path(p.layout)/f'{p.dataset}_{p.offset_h}'/str(p.seed)
    path = FP/sub/'fp'
    def read(name, cols):
        return pd.read_parquet(path/(name+'.parquet'),columns=cols.split(),use_threads=False)
    public = read('jobs','job_id public budget contract').query('public').set_index('job_id',verify_integrity=True)
    pre = read('prebid','job_id dc due hard termination')
    assert not pre.duplicated(KEY).any() and len(pre)==len(public)*4
    assert pre.groupby('job_id').dc.nunique().eq(4).all()
    announced=pre.loc[pre.dc.eq(0)].set_index('job_id').loc[public.index]
    assert len(public)==p.test_orders//2
    def reconstruct(data, attr):
        unit = dict(zip(np.round(S[attr],6),S['price']))
        assert len(unit)==len(S[attr])
        return data.round(6).map(unit)*public.contract*S['base_aud_per_h']
    a=reconstruct(announced.termination,'termination')
    b=reconstruct(announced.hard-announced.due,'grace')
    err1=(a-public.budget).abs()
    err2=(b-public.budget).abs()
    grid=read('grid','hour price1 price2 price3 price4')
    prices=grid.loc[grid.hour.between(0,168,inclusive='left')].drop(columns='hour')
    assert len(prices)==672
    base=dict(window=p.window,layout=p.layout,seed=p.seed,n=len(public),from_termination=int((err1<1e-8).sum()),
              from_grace=int((err2<1e-8).sum()),intervals=len(prices),different_price=int((prices.max(axis=1)-prices.min(axis=1)>1e-8).sum()))
    if p.dataset!='kestrel':return base,None
    q=read('quotes','job_id public dc time n_registered unit_price fp_win_prob fp_cost_type').query('public')
    f=read('feedback','job_id dc public won time').query('public').rename(columns={'time':'outcome_h'})
    z=q.merge(f[KEY+['won','outcome_h']],on=KEY,validate='1:1')
    assert len(q)==len(z)==len(f)
    base.update(bids=len(q),lowest=int(q.fp_cost_type.eq(.2).sum()))
    target=z.loc[z.n_registered.eq(4)&z.unit_price.eq(.4)].copy()
    target['outcome_h']+=p.offset_h
    target['time']+=p.offset_h
    return base,target.assign(window=p.window,layout=p.layout,seed=p.seed)

def main():
    OUT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        records,frames=zip(*pool.map(inspect,PLAN.itertuples(index=False)))
    audit=pd.DataFrame(records)
    audit.to_csv(OUT/'budget_grid.csv',index=False)
    print(audit[['n','from_termination','from_grace','intervals','different_price']].sum().to_string())
    print(audit.groupby('window')[['bids','lowest']].sum().to_string())
    raw=pd.concat([x for x in frames if x is not None],ignore_index=True)
    first=raw[raw.window.eq('Kestrel W1')]
    second=raw[raw.window.eq('Kestrel W2')]
    assert first.outcome_h.max()<second.time.min()
    print('Labels all visible before W2',first.outcome_h.max(),second.time.min())
    results=[]
    for layout in sorted(first.layout.unique()):
        hist=first[first.layout.eq(layout)]
        freq=hist.groupby(['seed','dc']).won.agg(['size','mean']).rename(columns={'size':'past_n','mean':'pred_history'})
        assert len(freq)==20 and (freq.past_n>0).all()
        merged=second.join(freq,on=['seed','dc'],validate='m:1')
        assert not merged.pred_history.isna().any()
        merged['brier_fp']=(merged.won.astype(float)-merged.fp_win_prob)**2
        merged['brier_history']=(merged.won.astype(float)-merged.pred_history)**2
        if layout==PRIOR:
            merged.to_csv(OUT/'heldout_quotes.csv.gz',index=False)
            print('Base history size',len(hist),'W2',len(merged),'W2 wins',merged.won.sum())
        for seed,group in [('all',merged),*merged.groupby('seed')]:
            row=group[['fp_win_prob','pred_history','won','brier_fp','brier_history']].mean().to_dict()
            results.append(dict(prior_layout=layout,seed=seed,records=len(group),**row))
    out=pd.DataFrame(results)
    print(out[out.seed.eq('all')].round(6).to_string(index=False))
    print('Improvement counts',int((out[out.seed.ne('all')].brier_history<out[out.seed.ne('all')].brier_fp).sum()))
    out.to_csv(OUT/'forecast_comparison.csv',index=False)
    m=pd.read_csv(LONG/'mahrl/market.csv')
    fail=m.query("window in ['Kestrel W1','Kestrel W2']").copy()
    assert (fail.awarded+fail.above_budget==fail.public_n).all()
    for key in ('public_multi','above_budget','awarded'):
        fail[key+'_pct']=100*fail[key]/fail.public_n
    funnel=fail.groupby('window')[['public_multi_pct','above_budget_pct','awarded_pct','coverage']].mean()
    print(funnel)
    funnel.to_csv(OUT/'kestrel_mahrl.csv')
    sample=LONG/'mahrl/paths/cards_27_28_28_28/kestrel_288/101'
    bids=pd.read_parquet(sample/'bids.parquet').query("job_id=='16210'")
    job=pd.read_parquet(sample/'jobs.parquet').query("job_id=='16210'")
    order=pd.read_parquet(sample/'orders.parquet').query("job_id=='16210' and route=='public'")
    assert len(bids)==4 and bids.status.eq('valid').all() and not bids.won.any()
    assert len(job)==len(order)==1 and order.iloc[0].decision=='over_budget'
    assert bids.unit_price.min()*job.contract.iloc[0]>job.budget.iloc[0]
    example=bids.merge(job[['job_id','contract','budget','tier']],on='job_id').merge(order[['job_id','decision']],on='job_id')
    example['center']='DC'+(example.bidder+1).astype(str)
    example.to_csv(OUT/'order_16210.csv',index=False)
    # Use disjoint test weeks. Average layouts within seed and week, then weeks, then seeds.
    rows=[]
    for stage in ['epoch010','last','selected']:
        root=LONG if stage=='selected' else LONG/stage
        for arm in ['mahrl','dron','nfsp']:
            mm=pd.read_csv(root/arm/'market.csv')
            assert len(mm)==75
            np.testing.assert_allclose(4*mm.profit,mm.local_rev+mm.public_rev-mm.fines-mm.electricity-mm.transfer-mm.auction,atol=1e-7,rtol=0)
            daily=mm.groupby(['window','seed'])[['profit','public_margin','coverage','gpu_util']].mean().reset_index()
            pooled=daily.groupby([daily.window.str.split().str[0],'seed'])[['profit','public_margin','coverage','gpu_util']].mean().groupby(level=0).mean()
            rows.append(pooled.reset_index().assign(stage=stage,arm=arm))
    table=pd.concat(rows,ignore_index=True)
    table.to_csv(OUT/'checkpoints_recomputed.csv',index=False)
    print(table.pivot_table(index=['window','arm'],columns='stage',values='profit').round(2))
    responses=pd.read_csv(PROJECT/'half_pricing/results/summary/response_seed.csv')
    x=responses.query("stage=='full'").copy()
    a,b=x.fp_vs_park-x.park_vs_park,x.fp_vs_fp-x.park_vs_fp
    x['reversed']=(a*b<0)&(a.abs()>5)&(b.abs()>5)
    print(x.groupby('window').reversed.agg(['size','sum']))
    x.to_csv(OUT/'opponent_switch.csv',index=False)
    print(x[x.reversed & x.window.eq('Kestrel W2')].head(1)[['window','seed','dc','park_vs_park','fp_vs_park','park_vs_fp','fp_vs_fp']].to_string(index=False))
if __name__=='__main__':main()
