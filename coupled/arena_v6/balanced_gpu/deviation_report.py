"""Offline only. Seller margin after metered electricity, paired changes in the full ledger."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .run import HERE, v, digest, W

def receipts(out):
    data=HERE/'data'
    layouts=pd.read_csv(data/'layouts.csv').query('balanced')
    rows=[]
    for ds,offs in v.CFG['windows'].items():
        for off in offs:
            for layout in layouts[layouts.window==W[off]].layout:
                for seed in v.CFG['seeds']:
                    p=data/layout/'full'/f'{ds}_{off}'/str(seed)/'park'
                    meta=json.loads((p/'verified.json').read_text())
                    assert meta['verified']
                    def read(name):
                        n=name+'.parquet'
                        assert digest(p/n)=={**meta['hashes'],**meta['trace_hashes']}[n]
                        return pd.read_parquet(p/n)
                    j=read('jobs').query('arrival>=0 and outsourced').set_index('job_id')
                    if j.empty:continue
                    a=read('orders').set_index('job_id').loc[j.index]
                    b=read('bids').query('status=="valid"')
                    f=read('feedback').query('won').set_index('job_id').loc[j.index]
                    q=read('quotes').merge(j.reset_index()[['job_id','executor']],left_on=['job_id','dc'],
                                           right_on=['job_id','executor'],validate='1:1').set_index('job_id').loc[j.index]
                    np.testing.assert_allclose(j.payment-j.credit-f.energy_cost,f.reward,atol=1e-8)
                    np.testing.assert_array_equal(f.dc,j.executor)
                    np.testing.assert_allclose(a.best_cost,b[b.won].set_index('job_id').loc[j.index].all_in)
                    records=j[['owner','executor','customer','actual','est','contract','status','payment','credit','transfer']].copy()
                    records['owner']+=1;records['executor']+=1
                    second=b[~b.won].groupby('job_id').all_in.min().reindex(j.index)
                    assert (second.notna()==(a.valid>=2)).all()
                    # Optimistic upper bound: ignore buyer fallback, price ticks, tie risk and credit.
                    records['max_receipt_vs_rivals']=second-a.best_cost+j.unit_price*a.hours
                    records['multi']=a.valid>=2
                    records['ex_ante_cost']=q.cost_aud
                    records['direct_electricity']=f.energy_cost
                    records['direct_margin']=f.reward
                    records['loss']=f.reward<-1.e-7
                    records['subset']=records.multi & records.status.eq('on_time')
                    records['below_power_even_at_tie']=records.subset & (records.max_receipt_vs_rivals<f.energy_cost-1.e-7)
                    rows.append(records.assign(window=W[off],layout=layout,seed=seed).reset_index())
    trades=pd.concat(rows,ignore_index=True)
    assert not trades.duplicated(['window','layout','seed','job_id']).any()
    trades.to_csv(out/'park_sales.csv',index=False)
    trades.assign(overrun=trades.actual>trades.est).groupby(['window','overrun']).agg(
        trades=('job_id','size'), losses=('loss','sum'), loss_fraction=('loss','mean'),
        mean_margin=('direct_margin','mean'), mean_electricity=('direct_electricity','mean')
    ).to_csv(out/'duration_risk.csv')
    by=trades.groupby('window')
    summary=by[['payment','credit','direct_electricity','direct_margin','loss']].mean()
    summary['trades']=by.size()
    summary[['subset','below_power_even_at_tie']]=by[['subset','below_power_even_at_tie']].sum()
    summary['below_fraction']=summary.below_power_even_at_tie/summary.subset
    summary.to_csv(out/'park_margins.csv')
    print(summary.round(5).to_string())

def paired(out):
    keys=['window','seed','layout','dc']
    data=HERE/'data'
    existing=pd.read_csv(data/'centers.csv').query("arm in ['park','fp']").merge(
        pd.read_csv(data/'layouts.csv').query('balanced')[['window','layout']],on=['window','layout'],validate='m:1')
    new=pd.read_csv(out/'centers.csv')
    assert len(existing)==600 and len(new)==2400
    d=pd.concat([existing,new],ignore_index=True)
    d['profit_of_other_three']=d.groupby(['window','layout','seed','arm']).profit.transform('sum')-d.profit
    assert new.arm.str.fullmatch(r'(park|fp)_dc[1-4]').all()
    d=d[(~d.arm.str.contains('_dc')) | (d.arm.str[-1]==d.dc.astype(str))].copy()
    d['own']=d.arm.str.split('_').str[0]
    d['others']=np.where(d.arm.str.contains('_dc'),d.own.map({'park':'fp','fp':'park'}),d.own)
    np.testing.assert_allclose(d.profit,d.revenue+d.sold+d.credit_in-d.bought-d.credit_out-d.electricity-d.auction-d.transfer-d.fines,atol=1.e-7)
    for col in ('orders','revenue','gpus','cpus','reference_h'):
        g=d.groupby(keys)[col]
        assert (g.max()-g.min()).abs().max()<1.e-7
    assert len(d)==1200 and not d.duplicated(keys+['own','others']).any()
    d.to_csv(out/'payoffs.csv',index=False)
    fees='profit profit_of_other_three sold bought credit_in credit_out fines electricity transfer auction sell_n buy_n bid_count gpu_util'.split()
    wide=d.pivot(index=keys,columns=['own','others'],values=fees)
    assert not wide.isna().any().any()
    pairs=pd.DataFrame(index=wide.index)
    for other in ('park','fp'):
        for x in ('park','fp'):
            pairs[x+'_vs_'+other]=wide['profit',x,other]
        for field in fees:
            pairs['delta_'+field+'_vs_'+other]=wide[field,'fp',other]-wide[field,'park',other]
    base=pairs.reset_index()
    for tag,r in [('layout',base),('seed',base.drop(columns='layout').groupby(['window','seed','dc']).mean().reset_index()),
                  ('center',base.drop(columns=['seed','layout']).groupby(['window','dc']).mean().reset_index())]:
        a,b=r.delta_profit_vs_park,r.delta_profit_vs_fp
        r['min_gap']=np.minimum(a.abs(),b.abs())
        r['max_gap']=np.maximum(a.abs(),b.abs())
        r['both_unchanged']=r.max_gap<=1e-7
        for t in (0,1,5,10):
            r[f'flip_{t}']=(a*b<0)&(r.min_gap>t+1.e-7)
        # Equal ex ante mixture of the two opponent types. Hindsight bound, not a new policy.
        informed=(r[['park_vs_park','fp_vs_park']].max(axis=1)+r[['park_vs_fp','fp_vs_fp']].max(axis=1))/2
        fixed=np.maximum(r.park_vs_park+r.park_vs_fp,r.fp_vs_park+r.fp_vs_fp)/2
        r['value_of_type']=informed-fixed
        np.testing.assert_allclose(r.value_of_type,np.where(a*b<0,r.min_gap/2,0),atol=1.e-8)
        r['interaction']=b-a
        r.sort_values('min_gap',ascending=False).to_csv(out/f'paired_{tag}.csv',index=False)
        z=r.groupby('window')
        summary=z[['both_unchanged','flip_0','flip_1','flip_5','flip_10']].sum()
        summary['n']=z.size()
        summary['mean_value_of_type']=z.value_of_type.mean()
        summary['median_max_abs']=z.max_gap.median()
        summary['max_abs']=z.max_gap.max()
        summary.to_csv(out/f'summary_{tag}.csv')
        print(tag,summary.round(3).to_string(),sep='\n')
        print(r[r.flip_0].nlargest(4,'min_gap')[[n for n in keys if n in r]+['delta_profit_vs_park','delta_profit_vs_fp']].round(3).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    p.add_argument('--only',choices=['receipts','paired'])
    opts=p.parse_args()
    if opts.only!='paired':receipts(opts.path)
    if opts.only!='receipts':paired(opts.path)
