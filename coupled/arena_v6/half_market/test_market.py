"""Tests at the boundary of external procurement, signed customer obligations and the old B2B market."""
from dataclasses import replace
import pandas as pd
import numpy as np
import pytest
from arena_v5.protocol import Terms
from .runner import v, run_path, alternatives, check, ARCH
from .market import award,partition

def offer(dc,price):
    return Terms('j',dc,price,1.,2.,10.,0.,0.,'firm')

def test_budget_and_price():
    assert award([],2.,1,'j',9)==(None,None)
    assert award([offer(1,.21)],2.,1,'j',9)[0] is None
    w,_=award([offer(1,.2)],2.,1,'j',9)
    assert w.payment==2.
    w,_=award([offer(1,.2),offer(2,.14),offer(3,.17)],2.,1,'j',9)
    assert w.seller==2 and w.payment==pytest.approx(1.4)

def test_four_equal_offers():
    q=[offer(i,.1) for i in range(4)]
    draws=[award(q,1.,i,'j',9)[0].seller for i in range(512)]
    assert set(draws)==set(range(4))
    assert draws==[award(q,1.,i,'j',9)[0].seller for i in range(512)]

@pytest.mark.parametrize('ds,off',[('kestrel',288),('kestrel',552),('alibaba',1320),('alibaba',2160)])
def test_randomization(ds,off):
    x=v.inputs(ds,off,101,168)
    pub=partition(x,101,off)
    assert pub==partition(x[['job_id','owner','arrival']].sample(frac=1,random_state=91),101,off)
    assert len(pub)==(x.arrival>=0).sum()//2
    assert not set(x.loc[x.arrival<0,'job_id'])&pub
    assert np.ptp(x.loc[(x.arrival>=0)&~x.job_id.isin(pub),'owner'].value_counts())<=1

@pytest.mark.parametrize('ds,off,arm',[('kestrel',288,'park'),('alibaba',2160,'ewa')])
def test_unchanged_when_no_public(ds,off,arm):
    layout=next(k for k,t in alternatives(ds,off).items() if t['balanced'])
    x,sim,y=run_path(ds,off,101,layout,arm,168,False)
    check(sim,x,y,off)
    base=ARCH/'data'/layout/'full'/f'{ds}_{off}'/'101'/arm
    for name,t in y.items():
        if name=='jobs':t=t.drop(columns=['public','frozen_owner','budget'])
        pd.testing.assert_frame_equal(t,pd.read_parquet(base/(name+'.parquet')),check_dtype=False,check_exact=True)

def test_no_double_credit():
    ds='kestrel';off=288
    layout=next(k for k,t in alternatives(ds,off).items() if t['balanced'])
    x,sim,y=run_path(ds,off,101,layout,'fp',24)
    audit,extra,_=check(sim,x,y,off)
    assert audit['public_lottery_checked'] and audit['public_ties']>0
    assert audit['verified_public_wins']>0
    k=y['jobs'].query('public and owner>=0').index[0]
    y['jobs'].at[k,'payment']=.01
    with pytest.raises(ValueError,match='public internal transfer'):check(sim,x,y,off)

def test_rejected_no_cash():
    ds='alibaba';off=2160
    layout=next(k for k,t in alternatives(ds,off).items() if t['balanced'])
    x,sim,y=run_path(ds,off,101,layout,'park',24)
    check(sim,x,y,off)
    failed=y['jobs'].query('status=="rejected"')
    assert len(failed) and failed.start.isna().all() and not y['ledger'].job_id.isin(failed.job_id).any()
    assert not y['schedule'].job_id.isin(failed.job_id).any()
