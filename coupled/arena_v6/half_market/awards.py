"""Check zero-price and tie frequency for the public channel, after all paths have closed."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np
import sys
from .report import W,schemes,HOM,KEY,digest

def audit(task):
    root,row=task
    ds=row.window.split()[0].lower()
    off={name:k for k,name in W.items()}[row.window]
    path=root/row.layout/f'{ds}_{off}'/str(row.seed)/row.arm
    data=pd.read_parquet(path/'jobs.parquet')
    j=data.query('public and owner>=0').set_index('job_id')
    o=pd.read_parquet(path/'bids.parquet').query('owner==-1 and status=="valid"')
    f=pd.read_parquet(path/'feedback.parquet').query('won and public').set_index('job_id').loc[j.index]
    rivals=o[~o.won].groupby('job_id').all_in.min().reindex(j.index)
    assert len(j)==row.awarded
    assert np.isclose(f.reward.sum(),row.public_margin)
    win=j.customer
    tied=(rivals.round(9)==win.round(9))
    assert tied.sum()==row.public_ties
    # Reranking price alone with the original bidder, schedule, penalty and realized bill fixed.
    room=np.minimum(rivals,j.budget)-j.fine-f.energy_cost
    eligible=rivals.notna()
    assert len(j)==len(f) and j.index.equals(f.index)
    return {**{k:getattr(row,k) for k in KEY},'zero':(win==0).sum(),'wins':len(j),'tied':tied.sum(),
        'unique_low':(eligible&~tied).sum(),'contested':eligible.sum(),
        'positive':(eligible&(f.reward>1.e-7)).sum(),'margin_possible':(eligible&(room>1.e-7)).sum(),
        'no_margin_even_at_tie':(eligible&(room<=1.e-7)).sum(),'positive_no_tie':(eligible&~tied&(f.reward>1.e-7)).sum(),
        'late':(j.status=='late').sum(),'terminated':(j.status=='terminated').sum(),
        'below_energy':(win<f.energy_cost-1e-7).sum()}

def main(root):
    core=pd.read_csv(root/'market.csv').query('arm in @HOM')
    out=root/'summary'
    with ThreadPoolExecutor(6) as pool:
        d=pd.DataFrame(pool.map(audit,[(root,k) for k in core.itertuples()]))
    d.to_csv(out/'award_layout.csv',index=False)
    _,z,_=schemes(d)
    for k in ('tied','zero','below_energy'):
        z[k+'_pct']=100*z[k]/z.wins
    z['ceiling_loss_pct']=100*z.no_margin_even_at_tie/z.contested
    z.to_csv(out/'awards.csv',index=False)
    print(z[z.window.isin(['Kestrel','Alibaba'])].round(2).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
