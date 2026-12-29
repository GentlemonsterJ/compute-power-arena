"""Grid and NDANE checks. Only uses local synthetic fixtures."""
import numpy as np
from numpy.testing import assert_allclose as close
from gridbench import Grid,Pairs,coordinate,gs
from legacy.ndane import central
from legacy.grid import qp


def network():
    return Grid(np.array([.004,.004,.003,.002]),np.array([.0006,.0007,.0005,.00066]),
                np.array([20,16,11,9]))


def test_reserve_dispatch():
    g=network()
    rg=np.random.default_rng(938)
    x=rg.uniform(g.idle,g.full,(2000,4))
    x[:3]=np.array([g.idle,g.full,g.idle+[1,0,0,0]*(g.full-g.idle)])
    d=rg.uniform(3100.,12200.,len(x))
    p=rg.uniform(-49.,450.,len(x))
    r=g.clear(x,d,p)
    delta=r['price']-p[:,None]
    close(r['price'],g.prices(x,d,p),atol=1e-10)
    close(r['utility']+r['backup'],r['base']+x.sum(1),atol=1e-12)
    assert r['ratio'].shape==(len(d),37) and r['actual_ratio'].max()<=1+1e-10
    assert r['ratio'][0].max()<1 and r['ratio'][1,-5:].min()>1
    close(r['price'][0],p[0])
    assert np.ptp(r['price'][2])>100.
    assert r['voltage'].min()>=.95 and r['voltage'].max()<=1.05
    # Feasibility and KKT complementarity (congested/unused generators).
    flow=r['actual_flow'][:,-4:]
    h=r['common']*g.k0
    close((r['utility']-r['base']-g.shared)*h,0,atol=1e-12)
    close((flow-g.firm)*(delta-h[:,None]),0,atol=1e-10)
    assert (delta>=h[:,None]-1e-10).all() and min(h)>=0.
    close(delta,r['local']*g.k,atol=1e-10)
    # Independently solve a constrained quadratic dispatch in kW.
    for j in range(14):
        L=np.r_[g.qcap,g.lcap]*1e3
        bound=np.maximum(0,np.r_[0.,x[j]-g.firm])*1e3
        need=(x[j].sum()-g.shared)*1e3
        A=np.vstack([np.eye(5),np.ones((1,5))])
        sol=qp(np.diag(np.r_[g.k0,g.k]/1e3),np.zeros(5),A,np.r_[bound,need],np.r_[L,np.inf],
               tol=1e-9)
        close(sol.x/1e3,np.r_[r['common'][j],r['local'][j]],atol=2e-8)


def test_price_gradients():
    g=network()
    rng=np.random.default_rng(555)
    x=rng.uniform(g.idle+.2*(g.full-g.idle),g.full-.00001,(100,4))
    d=np.full(len(x),7800.)
    p=np.full(len(x),-35.)
    r=g.clear(x,d,p)
    for i in range(4):
        dx=np.eye(4)[i]*1e-8
        derivative=(g.clear(x+dx,d,p)['cost']-g.clear(x-dx,d,p)['cost'])/(2.e-8)
        close(derivative,r['price'][:,i],atol=3.e-5)
    y=g.idle + .74*(g.full-g.idle)
    z=g.prices(y,None,67.)
    y[2]+=.00002
    assert g.prices(y,None,67.)[0]>z[0]


def test_piecewise_best_response():
    g=network()
    rng=np.random.default_rng(0)
    x=rng.uniform(0,g.full,(18000,4))
    h,prem=g._shadow(x)
    close(h/g.k0, np.maximum((x-prem/g.k).sum(1)-g.shared,0.),atol=1e-12)
    for i in range(4):
        lo,hi,slope,intercept=g._segments(x,i)
        where=(lo<=x[:,i,None]) & (x[:,i,None]<=hi)
        assert where.any(axis=1).all()
        close((slope*x[:,i,None]+intercept)[where],
              np.broadcast_to(prem[:,i,None],where.shape)[where],atol=1e-10)
    # Compare the closed-form minimum to 1,001 possible unilateral actions.
    x0=rng.uniform(g.idle,g.full,(24,4))
    f=np.minimum(x0[::2]-g.idle,g.full-x0[1::2])
    dom=Pairs(x0,f)
    p=rng.uniform(-30,330,(24,4))
    diag=rng.uniform(0,50,(24,4))
    x=rng.uniform(g.idle,g.full,(24,4))
    for i in range(4):
        best=g._best(x,i,dom,p[:,i],diag[:,i])
        z=np.linspace(0,1,1001)[:,None]*f[:,i]
        schedules=np.broadcast_to(x,(len(z)+1,24,4)).copy()
        schedules[:-1,::2,i]=x0[::2,i]-z
        schedules[:-1,1::2,i]=x0[1::2,i]+z
        schedules[-1,:,i]=best
        b=schedules[:,:,i]
        values=b*(g._shadow(schedules)[1][:,:,i]+p[:,i]+b*diag[:,i])
        cost=values[:,::2]+values[:,1::2]
        assert (cost[-1]-cost.min(0)).max()<1.e-10


def test_ndane():
    n=network()
    g=np.tile([[2.,1.],[1.,2.]],(2,1,1))
    a=np.array([[1.,1.],[2.,2.]])
    dom=Pairs(np.array([[1.,1.],[0.,0.]]),np.ones((1,2)))
    x,_=gs(dom,a,g,params=n.params)
    close(x,[[.6,.6],[.4,.4]],atol=1e-7)
    close(coordinate(a,g,x),[[2.8,2.8],[3.2,3.2]],atol=1e-7)
    close(x,central(dom,a,g),atol=1e-7)
    # Active common scarcity. Check each agent's regret against its best response.
    x0=n.idle+np.array([[.86],[.60]])*(n.full-n.idle)
    f=.3*(n.full-n.idle)[None,:]
    p=np.array([105.,112.]);d=np.full(2,7500.)
    result=n.nd(x0,f,d,p)
    assert result['ok'] and result['inner']>2 and result['gs_trace'].shape==(result['inner'],3)
    x=result['x']
    close(x.sum(0),x0.sum(0),atol=1e-12)
    assert (x>=n.idle).all() and (x<=n.full).all()
    close(result['lam'],n.clear(x,d,p)['price'],atol=1.e-8)
    assert result['gamma'][0,0,1]>0 and result['reserve_jacobian'][0,0,1]>0
    assert np.max(abs(x-x0))>.0001
    for i in range(4):
        a=result['a'];g=result['gamma']
        lin=coordinate(a,g,x)[:,i]-g[:,i,i]*x[:,i]
        close(n._best(x,i,Pairs(x0,f),lin,g[:,i,i]),x[:,i],atol=2.e-8)
    # Force a binding original radial branch; locked demand cannot respond.
    n.g.limits[0]=1.
    n.params.update(outer_max=3)
    fail=n.nd(x0,0*f,d,p)
    assert not fail['ok'] and not fail['secure'] and fail['outer']==3
    assert fail['W'][0,0]>1e-10 and fail['W'][0,1]==1e-10
    # No silent replacement of an infeasible dispatch.
    try:n.clear(x0,d,p)
    except ArithmeticError:pass
    else:raise AssertionError('infeasible grid returned')


if __name__=='__main__':
    for check in (test_reserve_dispatch,test_price_gradients,test_piecewise_best_response,test_ndane):
        check()
        print(check.__name__,'passed')
