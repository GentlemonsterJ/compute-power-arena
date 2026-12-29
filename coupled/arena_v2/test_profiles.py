from copy import copy
from dataclasses import replace
import numpy as np
import pytest

from profiles import apply_profiles, probabilities, CFG, WAIT_H
from trial import build_case, V6
from scenarios import scenario


@pytest.fixture(scope='module',params=[('kestrel',288,101),('alibaba',2160,105)])
def case(request):
    ds,h,seed=request.param
    return build_case('P60_R60',ds,h,seed)


def test_replication_and_contracts(case):
    seed=case.meta['seed']
    names={}
    for shares in ['A','B','C','cycle','smooth']:
        s=copy(case)
        m=apply_profiles(s,'mix',shares,seed)
        if names:assert names==m
        names=m
        assert len(names)==sum(j.arrival>=s.w for j in s.jobs)
        if shares in ('A','B','C'):
            alt=scenario(dict(V6,overrides={'shares':CFG[shares]}),s.meta['dataset'],s.w+s.offset,seed)
            assert [j.owner for j in s.jobs if j.arrival>=s.w]==[j.owner for j in alt.jobs if j.arrival>=s.w]
        for j,k in zip(case.jobs,s.jobs,strict=True):
            if j.arrival<s.w:assert j==k
            else:
                assert replace(k,owner=j.owner,mobile=j.mobile)==j
                if shares=='B':assert j.owner==k.owner
                assert k.mobile=={'base':False,'trade':True,'flex':j.mobile}[m[j.id]]
    assert set(names.values())=={'base','trade','flex'}
    assert WAIT_H['base']<WAIT_H['trade']<WAIT_H['flex']


def test_factors(case):
    seed=case.meta['seed']
    v={};labels={}
    for mode in ('legacy','mix','wait_only','mobile_only'):
        s=copy(case)
        labels[mode]=apply_profiles(s,mode,'B',seed)
        v[mode]=s.jobs
    assert v['legacy']==v['wait_only']==case.jobs
    assert v['mix']==v['mobile_only']
    assert labels['legacy']==labels['mobile_only']
    assert labels['mix']==labels['wait_only']
    assert set(labels['legacy'].values())=={'legacy'}


def test_no_actual_or_suffix_dependency(case):
    seed=case.meta['seed']
    a,b=copy(case),copy(case)
    a.actual=None
    b.actual=object()
    cut=case.w+24.
    b.jobs=tuple(j for j in case.jobs if j.arrival<cut)
    x=apply_profiles(a,'mix','smooth',seed)
    y=apply_profiles(b,'mix','smooth',seed)
    assert all(x[k]==v for k,v in y.items())
    assert b.jobs==tuple(j for j in a.jobs if j.arrival<cut)


def test_external_clock():
    h=np.array([0,5.99,6,12,18,24])
    np.testing.assert_allclose(probabilities('cycle',h,101),np.asarray(CFG['cycle'])[[0,0,1,2,3,0]])
    p=probabilities('smooth',h,101)
    np.testing.assert_allclose(p.sum(1),1.)
    assert np.all(p>0)
    assert np.array_equal(p[:4],probabilities('smooth',h[:4],101))
    assert not np.array_equal(p,probabilities('smooth',h,102))
    np.testing.assert_allclose(probabilities('smooth',[6-1.e-8,6+1.e-8],101)[0],p[2])


def test_same_order_assignment_across_longer_horizon(case):
    seed=case.meta['seed']
    s=copy(case)
    extended=scenario(dict(V6,duration=168),s.meta['dataset'],s.w+s.offset,seed)
    labels=apply_profiles(s,'mix','smooth',seed)
    long=apply_profiles(extended,'mix','smooth',seed)
    assert all(labels[key]==long[key] for key in labels)
    assert s.jobs==extended.jobs[:len(s.jobs)]


def test_reject_bad_design(case):
    with pytest.raises(ValueError):apply_profiles(copy(case),'other','B',case.meta['seed'])
    with pytest.raises(ValueError):apply_profiles(copy(case),'mix','random',case.meta['seed'])
    with pytest.raises(ValueError):apply_profiles(copy(case),'mix','B',case.meta['seed']+1)
