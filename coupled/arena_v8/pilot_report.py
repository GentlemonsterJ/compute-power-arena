"""Independent verification and paired statistics for the late exploratory arm."""
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np
from .analyze import cert,par,save,OUT,ROOT,F,interval
from .demand import C

def read_path(p):
    row,centers=cert(p)
    if row['opp']=='self':
        b=par(p,'quotes').query('public').sort_values('market_seen')
        assert len(b)==row['public_bids']
        for _,z in b.groupby(['dc','n_registered','unit_price']):
            t=z.market_seen.to_numpy()
            assert np.all(np.diff(t)>0)
            start=np.searchsorted(t,t-C['lookback'])
            count=np.arange(len(z))-start
            sums=np.r_[0,z.observed_win.astype(int).cumsum()]
            w=sums[:-1]-sums[start]
            expected=(C['prior_count']*z.uncalibrated_p+w)/(C['prior_count']+count)
            np.testing.assert_array_equal(count,z.calibration_n)
            np.testing.assert_allclose(expected,z.win_p,rtol=1e-11)
    return row,centers

def main():
    rows=[]; sites=[]; comparisons=[]
    for suite,n in [('main',20),('mixed',80),('switch',320)]:
        paths=sorted(p.parent for p in (ROOT/'runs'/('pilot_'+suite)).glob('*/*/*/*/ok.json'))
        assert len(paths)==n,(suite,len(paths))
        with ThreadPoolExecutor(max_workers=6) as ex:data=list(ex.map(read_path,paths))
        rows.extend(dict(**r,suite=suite,variant='own_win') for r,c in data)
        sites.extend(dict(**z,suite=suite,variant='own_win') for r,c in data for z in c)
        x=pd.DataFrame([r for r,c in data])
        y=pd.read_csv(OUT/(suite+'_paths.csv')).query("arm=='joint'")
        idx=['window','seed','target','opp','layout']
        a=x.set_index(idx).sort_index()
        b=y.set_index(idx).sort_index()
        assert a.index.equals(b.index) and a.index.is_unique
        for col in ['reference_h','public_n','budget','jobs','public_h']:
            np.testing.assert_allclose(a[col],b[col])
        z=(a[F]-b[F]).reset_index().groupby(['window','opp','seed'])[F].mean().reset_index()
        comparisons.append(z.assign(suite=suite))
    df=save(pd.DataFrame(rows),'pilot_paths')
    assert (df.max_actual_loading_pct<=100.000001).all() and df.verified.all()
    save(pd.DataFrame(sites),'pilot_centers')
    seeds=save(df.groupby(['suite','window','opp','seed'])[F].mean().reset_index(),'pilot_seeds')
    save(seeds.groupby(['suite','window','opp'])[F].mean().reset_index(),'pilot_means')
    save(seeds.groupby(['suite','window','opp'])[F].std().reset_index(),'pilot_sd')
    diff=save(pd.concat(comparisons,ignore_index=True),'pilot_diff')
    ci=save(interval(diff,['suite','window','opp'],F),'pilot_ci')
    print(ci.query("suite in ('main','mixed') and metric in ('focal_profit','brier')").round(4).to_string(index=False))

if __name__=='__main__':main()
