from inputs_sg import *
from sim import public,system
from clearing import plan,schedule,bilateral,confirm,shadow
from src.ndane import Pairs
import pytest

def test_marginal():
    x=np.array([[.02,.03],[.04,.025]])
    f=.06;k=20000.
    firm,mu,cut=confirm(x,x*.3,f,k)
    np.testing.assert_allclose(firm.sum(1),[.05,.06])
    assert mu[0]==0.
    h=1e-8
    def obj(F):return k*.5*np.maximum(x.sum(1)-F,0)**2
    np.testing.assert_allclose(mu,(obj(f-h)-obj(f+h))/(2*h),atol=1e-5)
    assert ((x.sum(1)-firm.sum(1))>=-1e-12).all()
    with pytest.raises(ValueError):confirm(x,x,f,k)

def test_tariff_revises_plan():
    dom=Pairs(np.array([[.06,.04],[.01,.02]]),np.array([[.02,.015]]))
    a=np.array([[50.,50.],[60.,60.]])
    x,_=schedule(dom,a,np.inf,0)
    y,_=schedule(dom,a,.08,1000)
    assert x.sum()==0
    assert abs(y.sum()-.01)<1e-8

@pytest.mark.parametrize('n',[2,3,4,5])
def test_distributed(n):
    d=np.zeros((2,n));cap=np.ones(n)*4
    d[0,0]=10;d[1,1]=9
    def q(ask):
        return bilateral(d,d,np.zeros_like(d),cap,np.full(n,.0006),np.full_like(d,40),np.ones(n),ask,np.ones(n))
    r=q(np.zeros(n))
    assert abs(r['w']+r['w'].transpose(0,2,1)).max()<1e-10
    assert r['gap']<1e-4 and r['w'][0,0,1]>0 and r['w'][1,0,1]<0
    assert np.max(np.abs(q(np.ones(n))['w']))<.0001

def test_frozen_old_and_public_interface():
    s=data('kestrel',101)
    orig=legacy('kestrel',101,'B',.75)
    for k in ('cap','prior','owner','idle','mobile','pred','data','cpu','rrp','revenue','due','deadline'):
        np.testing.assert_allclose(getattr(s,k),getattr(orig,k),atol=1e-8)
    assert not set(vars(public(s))) & {'arr','runtime','owner','rrp','pred','due','deadline'}
    e=Dispatch(s,float(s.idle.sum()+.6*s.beta@s.cap))
    g=grid()
    def today():
        return plan(g,public(s),e.booked(0),locked(e,0),s.prior[:24],system(s,g)[1][:24],s.forecast_price[:24],e.F,'S4')
    a=today()
    s.runtime*=2;s.arr+=5;s.rrp+=30
    b=today()
    for k in ('confirmed','x','p','w','delay'):np.testing.assert_array_equal(a[k],b[k])

def test_episode_n3():
    cfg=dict(CFG,N=3,buses=[20,5,33],ownership=[.5,.25,.25],capacity_weights=[.35,.35,.3],pue=[1.2]*3)
    s=data('alibaba',102,False,cfg);g=grid(cfg)
    e=Dispatch(s,.0095)
    for t in range(0,72,24):
        sl=slice(t,t+24)
        r=plan(g,public(s),e.booked(t),locked(e,t),s.prior[sl],system(s,g)[1][sl],s.forecast_price[sl],e.F,'S4')
        e.allocate(t,r)
        assert r['w'].shape==(24,3,3)
        assert r['confirmed'].sum(1).max()<=e.F+1e-9
