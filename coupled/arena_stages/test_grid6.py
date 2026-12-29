"""V6 engineering validation only. No auction or market outcomes enter this file."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from grid6 import make_power, CFG
from power import Power
from src.grid import qp
from stream import load, INPUT


def full_network_qp(p, load_mw):
    """Independently solve all six upstream units and two local supply blocks
    at once, with the 46 branch limits and PTDF recomputed from the 35 angles.
    """
    ptdf = np.column_stack((np.zeros(len(p.edges)),
                            p.by_angle[:, 1:] @ np.linalg.inv(p.incidence[:, 1:].T @ p.by_angle[:, 1:])))
    g = p.grid
    A = ptdf[:, np.r_[p.gb, 34]]
    m = np.vstack((np.ones(8), np.eye(8), A))
    shift = ptdf @ load_mw
    lo = np.r_[load_mw.sum(), np.zeros(8), shift - p.limits]
    hi = np.r_[load_mw.sum(), g.cap, p.peak_cap, np.inf, shift + p.limits]
    Q = np.diag(np.r_[2*g.cost[:, 0], 0., 0.])
    c = np.r_[g.cost[:, 1], p.peak_price, p.emergency_price]
    z = qp(Q, c, m, lo, hi, 1e-10)
    return 0.5*(z.x @ Q @ z.x) + c @ z.x, z.x


@pytest.mark.parametrize('ds', ['kestrel','alibaba'])
def test_feeder_all_hours_and_power_conservation(ds):
    s = load(ds, hours=1)
    ts = pd.read_csv(INPUT/'aemo.csv')
    d, r = ts.TOTALDEMAND.to_numpy(), ts.RRP.to_numpy()
    # Fixed pattern of induced loads, not linked to any agent strategy.
    x = s.idle + (s.beta*s.cap)[None,:]*np.random.default_rng(11).uniform(0.,1.,(len(d),4))
    for cfg in [dict(grid='original'), dict(grid='scaled'), dict(grid='opf'),
                dict(grid='feeder_fixed'), *[dict(grid='feeder', pressure=j) for j in CFG['headroom']]]:
        p = make_power(cfg, s)
        z = p.clear(x, d, r)
        np.testing.assert_allclose(p.prices(x, d, r),z['price'], atol=5e-9)
        np.testing.assert_allclose(z['base'].sum(1), d*.0175, atol=1e-8)
        np.testing.assert_allclose(z['load'].sum(1), z['gen'].sum(1), atol=1e-8)
        np.testing.assert_allclose(z['load'].sum(1), d*.0175 + x.sum(1)*p.scale, atol=1e-8)
        np.testing.assert_allclose(z['flow'], z['angle']@p.by_angle.T, atol=1e-8)
        assert (abs(z['flow'])<=p.limits+1e-7).all()
        if cfg['grid'].startswith('feeder'):
            np.testing.assert_allclose(z['feeder_import'] + z['gen'][:,-1], x.sum(1)+z['feeder_bg'])
            np.testing.assert_allclose(z['flow'][:,-4:],x)
            assert not z['emergency'].any()
            assert (z['base'] >= 0).all()
        if p.mode=='fixed':
            np.testing.assert_allclose(z['price'], np.repeat(r[:,None],4,axis=1))
        if p.mode=='hybrid':
            np.testing.assert_allclose(z['node_price'], r[:,None] + (z['lmp'] - z['lmp0']))


def test_feeder_derivative_and_joint_qp():
    s = load('kestrel', hours=1)
    p = make_power({'grid':'feeder','pressure':'tight'},s)
    x = np.array([s.idle, s.idle+s.beta*s.cap, (s.idle+s.beta*s.cap)*3.])
    d = np.full(3,8000.)
    z = p.clear(x,d,75.)
    assert z['peaker'][0] == 0 < z['peaker'][1] < z['peaker'][2]
    assert z['emergency'][2] > 0.
    for i, load_mw in enumerate(z['load']):
        cost, generation = full_network_qp(p,load_mw)
        np.testing.assert_allclose(cost,z['cost'][i],rtol=1e-8,atol=2.e-6)
        np.testing.assert_allclose(generation[:6],z['gen'][i,:6],rtol=1e-7,atol=2.e-6)
        np.testing.assert_allclose(generation[-2:],[z['peaker'][i],z['emergency'][i]],atol=2.e-6)
    for i,b in enumerate(p.b):
        dx = np.eye(4)[i]*1e-5
        slope = (p.clear(x+dx,d,75.)['cost']-p.clear(x-dx,d,75.)['cost'])/2e-5
        np.testing.assert_allclose(slope,z['lmp'][:,b],atol=2e-6)
    assert np.all(z['gen'][1, -1]>0)
    assert np.all(z['lmp'][1, p.b]>z['lmp'][1,p.tap])
    np.testing.assert_allclose(p.prices(x, d, 75.), z['price'])
    np.testing.assert_allclose(p.prices(x[1],8000.,75.), z['price'][1])
    np.testing.assert_allclose(p.prices(x[None], d, 75.), z['price'][None])


def test_common_capacity_and_counterfactual():
    s = load('alibaba',hours=1)
    p = make_power({'grid':'feeder'},s)
    v = s.idle+s.beta*s.cap*.60
    before, after = v.copy(), v.copy()
    before[2] -= s.beta[2]*.5
    after[2] += s.beta[2]*.5
    z = p.clear([before,after],8000.,75.)
    assert z['price'][0,0] < z['price'][1,0]
    np.testing.assert_allclose(z['peaker'],[0.,s.beta[2]/2], rtol=1e-9, atol=1e-11)
    assert z['feeder_import'][1]==pytest.approx(p.limit)
    q = make_power({'grid':'feeder_fixed'},s)
    z0 = q.clear([before,after],8000.,75.)
    assert (z0['price']==75.).all()
    for field in ('flow','load','lmp','lmp0','cost','gen'):
        np.testing.assert_allclose(z0[field],z[field])
    # If background binds even in absence of DCs, the hybrid adder can be zero.
    q = make_power({'grid':'feeder','pressure':'peak','background_ratio':.85},s)
    b = q.clear([before, after], 12000., -35.)
    np.testing.assert_allclose(b['price'], -35.)
    np.testing.assert_allclose(q.prices(np.zeros(4),12000.,-35.),-35.)
    assert (b['peaker']>0).all()
    np.testing.assert_allclose(q.prices([before,after],12000.,-35.),b['price'])


def test_scaled_unit_accounting_and_limits():
    s = load('kestrel',hours=1)
    p = make_power({'grid':'scaled','scale':32}, s)
    u = Power('hybrid')
    x = np.array([s.idle,s.idle+s.beta*s.cap])
    d = np.array([8000.,232./u.factor])
    z = p.clear(x,d,80.)
    q = u.clear(x*32,d,80.)
    for field in z:
        np.testing.assert_allclose(z[field],q[field])
    np.testing.assert_allclose(p.prices(x,d,80.),q['price'],atol=1e-9)
    assert np.max(abs(z['flow'][1])/p.limits)==pytest.approx(1)
    np.testing.assert_allclose(32*(z['price']*x).sum(),(z['price']*(z['load']-z['base'])[:,p.b]).sum())
    with pytest.raises(ValueError):
        make_power({'grid':'scaled','scale':1.5},s)


def test_engineering_safety_and_information():
    s = SimpleNamespace(idle=np.full(4,.05), beta=np.full(4,.0003), cap=np.full(4,30))
    p = make_power({'grid':'feeder'},s)
    assert all(z is not s for z in vars(p).values())
    with pytest.raises(ArithmeticError):
        p.clear([[p.spur_limit+.1,0.,0.,0.]],8000.,0.)
    with pytest.raises(ValueError):
        make_power({'grid':'feeder','background_ratio':-1.},s)
    with pytest.raises(ValueError):
        make_power({'grid':'feeder','background_ratio':1000.},s)
    with pytest.raises(ValueError):
        make_power({'grid':'invalid'},s)
