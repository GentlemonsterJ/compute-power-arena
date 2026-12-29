"""Independent read-only check of six metrics and every certified full-week output."""
import argparse, hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from .results import BASE,read,METRICS
COUNTS={'runs/A':180,'runs/B':140,'runs/rotation':480,'controls/fixed':20,'controls/entry':60,
        'controls/owner':60,'controls/planning':60,'runs/layouts_A':330,'runs/layouts_B':165,'controls/price_signal':120}

def verify(path):
    cert=read(path/'verified.json')
    m,dc=read(path/'metrics.json')
    assert cert['verified'] and cert['input_reference_match'] and cert['hours']==168
    for key,h in cert['hashes'].items():
        if hashlib.sha256((path/key).read_bytes()).hexdigest()!=h:raise ValueError(str(path/key))
    def data(k,fields):
        return pd.read_parquet(path/(k+'.parquet'),columns=fields.split(),use_threads=False)
    live=data('jobs','job_id arrival actual status gpu_count owner public')
    assert live.job_id.is_unique
    live=live[live.arrival>=0]
    work=live.actual*live.gpu_count
    on=work[live.status.eq('on_time')].sum()
    assert len(live)==m['jobs'] and live.public.sum()==m['public_n'] and not live.status.isna().any()
    ledger=data('ledger','dc item amount time')
    assert ledger.time.between(0,360).all()
    sign=ledger.item.isin(['revenue','sold','credit_in']).astype(int)*2-1
    cash=(sign*ledger.amount).groupby(ledger.dc).sum().reindex(range(4),fill_value=0)
    np.testing.assert_allclose(cash,[d['profit'] for d in dc],rtol=0,atol=1.e-7)
    bill=ledger.loc[ledger.item.isin(['electricity','transfer']),'amount'].sum()
    grid=data('grid','q dc_mw base_mw busy_h1 busy_h2 busy_h3 busy_h4 max_line_pct balance_mw')
    assert grid.max_line_pct.max()<100.00001 and grid.balance_mw.abs().max()<1e-7
    grid=grid[grid.q.between(0,671)]
    assert list(grid.q)==list(range(672))
    plan=data('plan','q line_count_over')
    assert list(plan.q)==list(range(672))
    util=100*grid.filter(regex='^busy_h').values.sum()/(168*sum(d['gpus'] for d in dc))
    scores=[cash.mean(),bill/on if on else np.nan,100*on/work.sum(),util,
            (grid.dc_mw+grid.base_mw).max(),100*plan.line_count_over.sum()/(37*672)]
    stored=np.array([m[k] for k in METRICS])
    np.testing.assert_allclose(scores,stored,rtol=0,atol=1.e-7,equal_nan=True)
    return dict(path=str(path.relative_to(BASE)),hashes=len(cert['hashes']),arrivals=len(live),
        max_error=np.nanmax(abs(scores-stored)),**{k:w for k,w in zip(METRICS,scores)})

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    paths=[]
    for folder,count in COUNTS.items():
        parts=sorted(p.parent for p in (BASE/folder).glob('*/*/*/*/verified.json'))
        if not args.partial and len(parts)!=count:raise ValueError((folder,len(parts),count))
        paths.extend(parts)
    print('verifying',len(paths),flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        records=[]
        for i,s in enumerate(pool.map(verify,paths)):
            records.append(s)
            if (i+1)%200==0:print(i+1,flush=True)
    frame=pd.DataFrame(records)
    dest=BASE/('preview' if args.partial else 'results')
    dest.mkdir(exist_ok=True)
    frame.to_csv(dest/'reconciled.csv',index=False)
    print('files',frame.hashes.sum(),'max_abs_error',frame.max_error.max())
