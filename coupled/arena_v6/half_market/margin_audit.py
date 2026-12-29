"""Read-only attribution of realized public awards. What-if columns hold bids and execution fixed."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np
from .runner import HERE, HOM, W

def inspect(arg):
    root,r=arg
    off=next(k for k,v in W.items() if v==r.window)
    p=root/r.layout/f'{r.window.split()[0].lower()}_{off}'/str(r.seed)/r.arm
    j=pd.read_parquet(p/'jobs.parquet',columns='job_id arrival public status owner customer budget fine est actual contract gpu_count unit_price due start hard settled delay_penalty_rate termination_penalty'.split()).query('public and owner>=0').set_index('job_id')
    f=pd.read_parquet(p/'feedback.parquet',columns='job_id public won paid credit energy_cost reward'.split()).query('public and won').set_index('job_id')
    assert f.index.is_unique and j.index.is_unique and set(j.index)==set(f.index)
    j=j.join(f[['paid','credit','energy_cost','reward']])
    np.testing.assert_allclose(j.fine,j.credit)
    np.testing.assert_allclose(j.customer,j.paid)
    np.testing.assert_allclose(j.customer,j.contract*j.unit_price*j.gpu_count)
    np.testing.assert_allclose(j.reward,j.customer-j.fine-j.energy_cost)
    np.testing.assert_allclose(j.fine,np.where(j.status=='terminated',j.termination_penalty,np.maximum(0,j.settled-j.due)*j.delay_penalty_rate))
    np.testing.assert_allclose([j.reward.sum(),j.fine.sum(),j.energy_cost.sum(),j.customer.sum(),len(j)],
        [r.public_margin,r.public_fine,r.public_electricity,r.public_rev,r.awarded])
    assert (j.start+j.est<=j.due+1.e-7).all()
    assert (j[j.status!='on_time'].actual>j[j.status!='on_time'].est-1.e-7).all()
    j['pre_fine']=j.customer-j.energy_cost
    j['scaled_fine']=j.fine*j.customer/j.budget
    j['scaled_margin']=j.pre_fine-j.scaled_fine
    j['bill_h']=j.contract*j.gpu_count
    j['count']=1
    j['profitable']=j.reward>1.e-7
    j['fine_above_revenue']=j.fine>j.customer+1.e-7
    j['below_energy']=j.pre_fine< -1.e-7
    j['loss_by_fine']=(j.pre_fine>=-1.e-7)&(j.reward< -1.e-7)
    j['zero_wait_fail']=j.start.notna()&(j.actual>j.due-j.arrival+1.e-7)
    cols='count profitable fine_above_revenue below_energy loss_by_fine zero_wait_fail bill_h customer energy_cost pre_fine fine reward scaled_fine scaled_margin'.split()
    z=j.groupby('status')[cols].sum().reindex(['on_time','late','terminated'],fill_value=0)
    z.loc['all']=z.sum()
    return z.reset_index().assign(window=r.window,seed=r.seed,layout=r.layout,arm=r.arm)

def main():
    root=HERE/'results'
    data=pd.read_csv(root/'market.csv').query('arm in @HOM')
    assert len(data)==225
    with ThreadPoolExecutor(8) as pool:
        full=pd.concat(pool.map(inspect,[(root,r) for r in data.itertuples()]),ignore_index=True)
    keys=['window','arm','status']
    w=full.drop(columns='layout').groupby(keys+['seed']).mean().reset_index()
    ds=w.assign(window=w.window.str.split().str[0]).groupby(keys+['seed']).mean().reset_index()
    summary=pd.concat([w,ds]).drop(columns='seed').groupby(keys).mean().reset_index()
    summary['break_even_unit']=(summary.energy_cost+summary.fine)/summary.bill_h.replace(0,np.nan)
    summary['price_unit']=summary.customer/summary.bill_h.replace(0,np.nan)
    summary['positive_pct']=100*summary.profitable/summary['count'].replace(0,np.nan)
    out=HERE/'income_audit'
    out.mkdir(exist_ok=True)
    full.to_csv(out/'by_path.csv',index=False)
    summary.to_csv(out/'by_outcome.csv',index=False)
    print(summary.query("window=='Kestrel' or (window=='Alibaba' and status=='all')").round(4).to_string(index=False))
if __name__=='__main__':main()
