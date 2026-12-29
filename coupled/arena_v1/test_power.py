import numpy as np
import pytest

from power import Power


@pytest.mark.parametrize("mode", ["hybrid", "fixed", "opf"])
def test_forecast_batch_matches_exact_across_congestion(mode):
    rng = np.random.default_rng(1024)
    p = Power(mode)
    assert p._fast
    hours = np.r_[np.linspace(0.1, 219.8, 111), 220., 225., 235.]
    demand = hours/p.factor
    r = rng.uniform(-90,120,len(hours))
    x = rng.uniform(0.,.06,(5,len(hours),4))
    x[-1,-1,:] += 0.3
    expected = np.stack([p.clear(item,demand,r)["price"] for item in x])
    predicted = p.prices(x,demand,r)
    assert predicted.shape == x.shape
    assert np.allclose(predicted,expected,rtol=1e-11,atol=1e-10)
    assert np.allclose(p.prices(x[0,-1],demand[-1],r[-1]),expected[0,-1],atol=1e-9)
    if mode=="fixed":
        assert np.all(predicted==r[None,:,None])


def test_constrained_opf_balance_and_lmp_derivatives():
    p = Power("opf")
    x = np.array([[.1,.2,.3,.1],[.1,.2,.3,.1]])
    demand = np.array([140.,232.])/p.factor
    z = p.clear(x,demand,75.)
    assert (p.b+1).tolist()==[4,13,17,24]
    assert len(p.limits)==41
    assert np.all(p.limits>0)
    assert np.allclose(z["base"].sum(1),[140.,232.])
    assert np.allclose((z["load"]-z["base"])[:,p.b],x)
    assert np.allclose(z["load"].sum(1),z["gen"].sum(1))
    assert np.max(abs(z["flow"])-p.limits)<1e-7
    assert np.any(abs(abs(z["flow"][1])-p.limits)<1e-7)
    assert np.ptp(z["price"][1])>.1 and np.ptp(z["price"][0])<1e-9
    assert np.allclose(z["angle"][:,0],0)
    assert np.allclose(z["angle"]@p.by_angle.T,z["flow"])
    for i in range(4):
        h=np.eye(4)[i]*1.e-4
        slope=(p.clear(x+h,demand,75.)["cost"]-p.clear(x-h,demand,75.)["cost"])/2e-4
        np.testing.assert_allclose(slope,z["price"][:,i],atol=1e-6,rtol=0)


def test_no_dc_no_increment_hybrid_and_shapes():
    p = Power()
    r=np.array([-50.,60.])
    demand=np.array([8400.,13000.])
    z=p.clear(np.zeros((2,4)),demand,r)
    assert np.all(z["node_price"]==r[:,None])
    x=np.array([[.1,.2,.05,.04],[.03,.02,.01,.02]])
    z=p.clear(x,demand,r)
    assert (z["price"][0]<0.).all()
    np.testing.assert_allclose(z["node_price"],r[:,None]+z["lmp"]-z["lmp0"])
    inc=p.prices(x+[0,0,.001,0],demand,r)-z["price"]
    assert np.all(inc[:,0]>0.)
    assert not np.allclose(inc[1],inc[1,0],atol=1e-8)
    with pytest.raises(ValueError):
        p.prices(np.zeros((2,3)),demand,r)
    with pytest.raises(ValueError):
        p.prices(-x,demand,r)
    with pytest.raises(ValueError):
        Power("unknown")
