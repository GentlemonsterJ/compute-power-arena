"""Post-run checks independent of report aggregation. No contribution to decision inputs."""
from argparse import ArgumentParser
from pathlib import Path
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import numpy as np
import pandas as pd
from .run import ROOT, W, CFG
from arena_v4.run import dump,digest

def inspect_trial(p):
    q=json.loads(p.read_text())
    assert q['verified'] and q['allocation']=='equal' and q['max_profit_error']<1e-6
    files=q['hashes']|q['trace_hashes']
    for name,h in files.items():
        if digest(p.parent/name)!=h:
            raise ValueError(str(p.parent/name))
    return dict(window=W[q['offset']],seed=q['seed'],arm=q['arm'],stage=q['stage'],jobs=q['verified_jobs'],
        trades=q['verified_trades'],v5=q['matched_archive_tables'],files=len(files),inputs=q['inputs']['archive_sha256'],
        bill_err=q['max_bill_error'],profit_err=q['max_profit_error'],power_err=q['max_power_error_mw'],
        config=sha256(json.dumps(q['rights'],sort_keys=True).encode()).hexdigest())

def check_out(out,name,n):
    manifest=json.loads((out/'config.json').read_text())
    for path,checksum in manifest['sha256'].items():
        assert digest(ROOT.parent/path)==checksum, path
    market=pd.read_csv(out/'market_seeds.csv')
    centers=pd.read_csv(out/'center_seeds.csv')
    assert len(market)==n and len(centers)==4*n
    keys=['window','seed','arm','stage']
    with ThreadPoolExecutor(8) as pool:
        df=pd.DataFrame(pool.map(inspect_trial,sorted(out.glob('*/*/*/*/verified.json'))))
    assert len(df)==n and (df['v5'].sum()==(1920 if name=='archive' else 0))
    metrics=market.set_index(keys,verify_integrity=True).sort_index()
    trials=df.set_index(keys,verify_integrity=True).sort_index()
    pd.testing.assert_frame_equal(trials[['jobs','trades']],metrics[['jobs','trades']],check_dtype=False)
    cash=centers.set_index(keys+['dc'],verify_integrity=True).groupby(level=keys).sum(numeric_only=True)
    np.testing.assert_allclose(cash.profit, metrics.profit*4, atol=1e-6,rtol=0)
    np.testing.assert_allclose(cash.sold,cash.bought,atol=1e-6,rtol=0)
    np.testing.assert_allclose(cash.credit_in,cash.credit_out,atol=1e-6,rtol=0)
    assert metrics.measured_after_pct.max()<=1e-8
    print('PASS',name,n,df.files.sum(),'parquet checksums',flush=True)
    return df.assign(experiment=name)

def main():
    p=ArgumentParser()
    p.add_argument('root',type=Path)
    args=p.parse_args()
    root=args.root
    z=pd.concat([check_out(root/k,k,n) for k,n in
                 [('archive',1920),('solo',640),('depth_one',40),('alternates',80)]])
    assert z.groupby(['window','seed']).inputs.nunique().eq(1).all()
    # Compare any preserved pre-filter preflight outputs. They are never counted as new trials.
    repeats=0
    for item in (root/'preflight').glob('*/*/*/*/verified.json'):
        old=json.loads(item.read_text())
        new=json.loads((root/'archive'/item.relative_to(root/'preflight')).read_text())
        assert old['hashes']==new['hashes'] and old['trace_hashes']==new['trace_hashes']
        repeats+=1
    z.sort_values(['experiment','stage','window','arm','seed']).to_csv(root/'checked.csv',index=False)
    summary=dict(paths=len(z),jobs_including_replays=z.jobs.sum(),checksums=z.files.sum(),v5_exact=z.v5.sum(),
        preflight_replays_unchanged=repeats,unique_order_counts=z.groupby('window').jobs.first().to_dict(),
        max_power_diff_mw=z.power_err.max(),max_profit_diff=z.profit_err.max(),max_bill_diff=z.bill_err.max())
    dump(root/'audit.json',summary)
    print(summary,flush=True)
if __name__=='__main__':
    main()
