"""Independent numerical checks for the shared-capacity NDANE adaptation."""
import numpy as np
from scipy.optimize import minimize_scalar

from nd_shared import best_response, gs_shared, solve_nd
from src.ndane import Pairs, coordinate, solve
from src.grid import Radial


def test_equilibrium_no_scarcity():
    dom = Pairs(np.array([[1.,1.],[0.,0.]]), np.ones((1,2)))
    g = np.tile(np.array([[2.,1.],[1.,2.]]), (2,1,1))
    a = np.array([[1.,1.],[2.,2.]])
    x, it = gs_shared(dom, a, g, np.inf, 1.)
    assert it[-1] < 1e-6
    np.testing.assert_allclose(x, [[.6,.6],[.4,.4]], atol=1e-6)
    np.testing.assert_allclose(coordinate(a,g,x), [[2.8,2.8],[3.2,3.2]], atol=2e-6)


def test_single_agent_internalizes_own_scarcity_and_kink():
    # J = p * [1 + 2(p - .2)_+] + (1-p)*2: optimum p=.35, not .7 (price-taking).
    dom = Pairs(np.array([[1.],[0.]]),np.ones((1,1)))
    g = np.zeros((2,1,1))
    a = np.array([[1.],[2.]])
    x, _ = gs_shared(dom, a, g, [.2,np.inf], 2.)
    np.testing.assert_allclose(x[:,0],[.35,.65],atol=1e-12)
    x, _ = gs_shared(dom, a, g, [.2,np.inf], 20.)
    np.testing.assert_allclose(x[:,0],[.2,.8],atol=1e-12)


def test_best_responses_against_scalar_minimization():
    rng = np.random.default_rng(776)
    t = 400
    x = rng.uniform(.001, 1., t)
    h = x[::2] * rng.random(t//2)
    linear = rng.uniform(-50., 70., t)
    quad = rng.uniform(0., 40., t)
    residual = rng.uniform(-.5, 1.1, t)
    kappa = rng.uniform(0., 200., t)
    residual[::7] = np.inf
    quad[::3] = 0.
    kappa[::5] = 0.
    y = best_response(x,h,linear,quad,residual,kappa)
    for k, limit in enumerate(h):
        sl = slice(2*k, 2*k+2)
        def cost(z):
            p = x[sl] + np.array([-z,z])
            return (linear[sl] + .5*quad[sl]*p + kappa[sl]*np.maximum(p-residual[sl],0)) @ p
        z = x[2*k] - y[2*k]
        assert -1e-12 <= z <= limit + 1e-12
        np.testing.assert_allclose(x[sl].sum(), y[sl].sum(), atol=1e-12)
        comp = minimize_scalar(cost,bounds=(0.,limit),method="bounded",options={"xatol":1e-14})
        assert cost(z) <= min(cost(0),cost(limit),comp.fun) + 1e-10


def test_network_identity_shadow_and_unilateral_displacement():
    g = Radial(n=2)
    dom = Pairs(np.array([[.03,.03],[.01,.01]]), np.array([[.02,.02]]))
    bg = np.ones((2,1))*g.dist
    price = np.array([30.,70.])
    orig = solve(g,bg,price,dom)
    for F in (np.inf, 1.):
        res = solve_nd(g,bg,price,dom,F,1000.)
        for key in ("x","g","lam","w","m","hist"):
            np.testing.assert_array_equal(orig[key],res[key])
        assert np.all(res["shadow"] == 0.)
    F = np.array([.02,.09])
    kappa = 1000.
    res = solve_nd(g,bg,price,dom,F,kappa)
    assert res["converged"]
    x = res["x"]
    shadow = kappa*np.maximum(x.sum(1)-F,0)
    np.testing.assert_allclose(res["lam"],coordinate(res["a"],res["g"],x)+shadow[:,None])
    assert shadow[0] > 0 and np.max(abs(x-orig["x"])) > .001
    for i in range(2):
        def bill(z):
            trial=x.copy()
            trial[:,i]=dom.x0[:,i]+np.array([-z,z])
            prices=coordinate(res["a"],res["g"],trial)[:,i]+kappa*np.maximum(trial.sum(1)-F,0)
            return trial[:,i] @ prices
        m = minimize_scalar(bill,method="bounded",bounds=(0,dom.flex[0,i]),options={"xatol":1e-14})
        assert x[:,i] @ res["lam"][:,i] <= min(m.fun,bill(0),bill(.02))+1e-8


def test_first_pass_uses_updated_load_before_next_center():
    # A Jacobi pass would put both at [1,0]. With latest-response information,
    # the second agent moves 0.75 to the later hour to minimize own cost.
    from src.ndane import P
    dom = Pairs(np.array([[1.,1.],[0.,0.]]),np.ones((1,2)))
    a = np.array([[1.,1.],[2.,2.]])
    x, _ = gs_shared(dom, a, np.zeros((2,2,2)), [1.,3.], 2., params={**P,"max":1})
    np.testing.assert_allclose(x,[[1.,.25],[0.,.75]],atol=1e-12)
