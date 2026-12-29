"""V2 publication, validation isolation and real-input invariants."""
import numpy as np
import pandas as pd
import pytest
from predict import CFG, OUT, validation, read_data, rolling_predict, smoke, MODELS

def test_synthetic_history():
    smoke()

@pytest.mark.parametrize("ds",["kestrel","alibaba"])
def test_immutable_real_history(ds):
    x,_=read_data(ds)
    p=pd.read_parquet(OUT/f'families_{ds}.parquet')
    a=pd.read_parquet(OUT/f'pred_{ds}.parquet')
    assert a.job_id.is_unique
    np.testing.assert_equal(p['hist'].to_numpy(),x.v1.to_numpy()/3600)
    assert not {'actual','y','runtime','end','start','published','actual_runtime'} & set(a)
    assert (a.q50<=a.q85).all() and (a.q85<=a.q95).all()
    assert np.all(a[list(MODELS)].to_numpy()<=x.req.to_numpy()[:,None]/3600)
    # Freeze selection using only labels actually published before the intended
    # evaluation. Perturb all test-time outcomes to prove they cannot change it.
    method,score=validation(ds,x,p)
    modified=x.copy()
    cut=x.t>=CFG[ds]['freeze']*3600
    modified.loc[cut,'y']=999999
    alt,alt_score=validation(ds,modified,p)
    assert alt==method
    pd.testing.assert_frame_equal(score,alt_score)
    np.testing.assert_equal(a.loc[cut,'est'].to_numpy(),a.loc[cut,method].to_numpy())
    np.testing.assert_equal(a.loc[~cut,'est'].to_numpy(),a.loc[~cut,'hist'].to_numpy())
    for hour in CFG[ds]['evaluation_offsets']:
        sub=(p.arrival>=hour)&(p.arrival<hour+24)
        assert p.reports_since_reset[sub].eq(0).all()

def test_ties_and_time_boundary():
    ds='alibaba'
    x=pd.DataFrame({'job_id':list(map(str,range(100))),'y':np.arange(100,0,-1),'t':np.arange(100),'grp':0,'cpu':1,'req':np.inf})
    x.loc[95:,'t']=86400+100
    p=rolling_predict(x,ds)
    assert p.reports.eq(0).all()
    x.loc[95:,'t']+=1
    p=rolling_predict(x,ds)
    assert p.reports.iloc[95:].eq(95).all()
    assert p['hist'].iloc[95:].nunique()==1
