from schedule_b import solve, ND, TAKING, Menu, public_curve, Power
import numpy as np


def two_centers():
    return [Menu(np.array([[1.2,.2],[.2,1.2]]),np.zeros(2),np.array([0.,1.])) for _ in range(2)]


def test_price_taking_bunches_but_gs_coordinates_discrete_starts():
    alpha=np.full((2,2),60.)
    g=np.ones((2,2,2))
    x,_=solve(two_centers(),alpha,g,TAKING)
    assert np.allclose(x,[[.2,.2],[1.2,1.2]])
    x,h=solve(two_centers(),alpha,g,ND)
    assert np.allclose(x,[[.2,1.2],[1.2,.2]])
    assert len(h)==2 and h[-1]==0.


def test_own_effect_changes_incentive():
    alpha=np.array([[1.],[1.1]])
    g=np.array([[[2.]],[[.01]]])
    # A posted price does not charge for the effect of the extra unit on itself.
    def menu():
        return [Menu(np.array([[0.,1.],[1.,0.]]),np.zeros(2),np.array([1.,0.]))]
    x,_=solve(menu(),alpha,g,TAKING)
    y,_=solve(menu(),alpha,g,ND)
    assert x[0,0]==1 and y[0,0]==0


def test_public_curve_does_not_need_opponents():
    p=Power()
    d=np.array([8000.,13000.])
    r=np.array([60.,80.])
    a,g=public_curve(p,d,r,.01)
    x=np.array([[.025,.027,.012,.004],[.01,.005,.01,.012]])
    assert np.allclose(a+np.einsum("tij,tj->ti",g,x),p.prices(x,d,r),atol=1e-8,rtol=0)
