"""Ex-post tie diagnostic. Never imported into any running agent."""
import numpy as np
import pandas as pd
from .analyze import ROOT, OUT, par, save

def tie_stats(row):
    folder=ROOT/row.folder
    bid=par(folder,'bids').query("owner==-1 and status=='valid'").copy()
    bids=bid.merge(par(folder,'quotes',['job_id','dc','win_p','public']).query('public'),left_on=['job_id','bidder'],right_on=['job_id','dc'],validate='one_to_one')
    assert len(bids)==row.public_bids
    g=bids.groupby('job_id')
    bids['n']=g.bidder.transform('size')
    bids['lowest']=bids.unit_price.eq(g.unit_price.transform('min'))
    bids['tie_size']=g.lowest.transform('sum')
    paid=g.won.transform('any') & bids.lowest
    bids['lottery']=paid/bids.tie_size
    bids['binary']=paid*np.where(bids.tie_size==1,1,.5)
    assert np.allclose(g.lottery.sum(),g.won.sum())
    rows=[]
    for group,sub in [('all',bids),('four',bids[bids.n==4])]:
        if not len(sub):continue
        by=sub.drop_duplicates('job_id')
        rows.append(dict(window=row.window,seed=row.seed,group=group,n_orders=len(by),n_bids=len(sub),
                         p_model=sub.win_p.mean(),p_one_tie=sub.binary.mean(),p_multiple=sub.lottery.mean(),
                         actual=sub.won.mean(),tie_error=(sub.binary-sub.lottery).mean(),
                         remaining_error=(sub.win_p-sub.binary).mean(),four_equal_pct=100*by.tie_size.eq(4).mean(),
                         top_share=100*sub.unit_price.value_counts(normalize=True).max(),
                         modal_price=sub.unit_price.mode().iloc[0],distinct_prices=sub.unit_price.nunique()))
    return rows

def main():
    a=pd.read_csv(OUT/'main_paths.csv')
    rows=[x for row in a.query('arm=="joint"').itertuples() for x in tie_stats(row)]
    t=save(pd.DataFrame(rows),'ties_by_seed')
    avg=t.drop(columns=['seed','modal_price']).groupby(['window','group']).mean().reset_index()
    avg['seeds']=t.groupby(['window','group']).size().values
    save(avg,'ties_means')
    print(avg[['window','group','p_model','p_one_tie','actual','four_equal_pct','top_share']].round(4).to_string(index=False))
    allpaths=pd.concat([pd.read_csv(OUT/(s+'_paths.csv')).assign(suite=s) for s in ('main','mixed','switch')])
    assert len(allpaths)==1760 and allpaths.verified.all()
    for var in ['max_cash_error_aud','max_balance_error_mw','max_gpu_h_error']:
        assert allpaths[var].max()<1e-7
    assert (allpaths.max_actual_loading_pct<=100.000001).all()
    save(allpaths.groupby('suite').agg(paths=('verified','size'),passed=('verified','sum'),cash=('max_cash_error_aud','max'),balance=('max_balance_error_mw','max'),gpu=('max_gpu_h_error','max'),loaded_pct=('max_actual_loading_pct','max')).reset_index(),'verified')
    primary=a.query('arm=="joint"')
    for fld in ['awarded','no_registration','above_budget','rejected','public_n','public_bids','public_multi','public_reg','public_4','public_ties']:
        assert primary[fld].notna().all()
    save(primary.groupby('window')[['jobs','public_n','public_reg','no_registration','public_bids','public_multi','public_4','awarded','public_ties','above_budget','rejected','feedback_median_h','feedback_median_rounds','feedback_ge64']].mean().reset_index(),'funnel')
    d=[]
    for row in primary.itertuples():
        f=par(ROOT/row.folder,'prebid')
        by=f.groupby(['reason']).size()
        for why,n in by.items():
            d.append(dict(window=row.window,seed=row.seed,reason=why,n=n))
    save(pd.DataFrame(d),'entry_reasons')
if __name__=='__main__':main()
