"""Account for every public contribution by whether the two arms won the same jobs."""
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
ROOT=Path(__file__).parent.resolve()

def receipt(p):
    meta=json.loads((p/'ok.json').read_text())
    m=meta['metrics']
    t=m['target']
    f=pd.read_parquet(p/'feedback.parquet',columns=['job_id','dc','won','public','reward','paid','credit','energy_cost'],use_threads=False)
    q=f[f.public & f.dc.eq(t-1)].set_index('job_id',verify_integrity=True)
    assert len(q)==meta['centers'][t-1]['public_bids']
    assert np.isclose(q.reward.sum(),meta['centers'][t-1]['public_margin'])
    entry=pd.read_parquet(p/'prebid.parquet',columns=['job_id','dc','reason'],use_threads=False)
    reason=entry[entry.dc.eq(t-1)].set_index('job_id',verify_integrity=True).reason
    assert set(reason[reason.eq('quoted')].index)==set(q.index)
    return m,q,reason

def pair(p):
    m,a,reason_a=receipt(p)
    _,b,reason_b=receipt(p.with_name(p.name.replace('F_model','F_own')))
    z=a.join(b,how='outer',lsuffix='_model',rsuffix='_own')
    status=[]
    for k in ('model','own'):
        win=z['won_'+k]
        status.append(np.where(win.isna(),'absent',np.where(win.eq(True),'win','loss')))
    z['model'],z['own']=status
    z['reason_model']=reason_a.reindex(z.index)
    z['reason_own']=reason_b.reindex(z.index)
    assert z[['reason_model','reason_own']].notna().all().all()
    z['margin_diff']=z.reward_model.fillna(0)-z.reward_own.fillna(0)
    z['paid_diff']=z.paid_model.fillna(0)-z.paid_own.fillna(0)
    return z.reset_index().assign(**{k:m[k] for k in ('window','seed','target')})

def main():
    paths=sorted((ROOT/'runs/main').glob('*/*/mixed/F_model_dc*'))
    assert len(paths)==80
    with ThreadPoolExecutor(max_workers=8) as pool:
        z=pd.concat(pool.map(pair,paths),ignore_index=True)
    out=ROOT/'results'
    z.to_parquet(out/'overlap_orders.parquet',index=False,compression='zstd')
    g=z.groupby(['window','model','own']).agg(count=('job_id','size'),margin_diff=('margin_diff','sum'),paid_diff=('paid_diff','sum'))/20
    ci=pd.read_csv(out/'paired_ci.csv').query('versus=="own" and metric=="public_margin"').set_index('window')
    np.testing.assert_allclose(g.groupby(level=0).margin_diff.sum(),ci.loc[g.index.levels[0],'mean'],atol=1e-7)
    g.to_csv(out/'overlap.csv')
    misses=z.query('model=="absent" and own=="win"').groupby(['window','reason_model']).agg(count=('job_id','size'),lost_direct=('reward_own','sum'))/20
    misses.to_csv(out/'missed.csv')
    print(g.round(2).to_string())
    print(misses.round(2).to_string())
if __name__=='__main__':main()
