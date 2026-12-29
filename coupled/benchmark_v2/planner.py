"""Planner uses forecasts and locked capacity only. No access to the trace or event calendar."""
from pathlib import Path
import json
import numpy as np
from legacy import p2p
from legacy.ndane import Pairs,taking
from legacy.workload import forecast
ROOT=Path(__file__).resolve().parent
C=json.loads((ROOT/'config.json').read_text())
AD=p2p.N
T=C['horizon']
def displacement(x,z):
    out=x.copy()
    out[::2]-=z
    out[1::2]+=z
    return out

def bilateral(d,cap,locked,mobile,rate,beta):
    # The 24 hourly edge problems are independent. Exclude hours in which no
    # directed buy/sell pair can exist; leave quantities and inactive prices at 0.
    spare=(cap-locked-d)>1e-10
    buyers=mobile>1e-10
    ix=np.where(np.any((buyers[:,:,None]&spare[:,None,:])&~np.eye(4,dtype=bool),axis=(1,2)))[0]
    h=len(d)
    q=np.zeros((h,6));prices=q.copy()
    used=locked+np.minimum(cap-locked,d)
    if not len(ix):return q,prices,used,np.empty((0,4)),True,0.
    r=p2p.scalar(d[ix],cap,locked[ix],mobile[ix],rate[ix],beta,np.ones(4))
    q[ix],prices[ix],used[ix]=r['w'],r['p'],r['x']
    # Signed w[u,v] > 0 means u purchases service from v.
    assert np.min(used)>=-1e-8 and np.max(used-cap)<=1e-7
    assert np.min(d-p2p.matrix(q).sum(2))>=-1e-8
    return q,prices,used,r['hist'],r['ok'],r['gap']

def plan(method,g,hardware,past,locked,active,demand,price):
    idle,beta,cap=hardware
    d,mob,busy,movable=forecast(past,cap,locked)
    # Separate committed capacity from expected energy. A reservation guard is not a busy GPU.
    base=idle+(active-locked)*beta
    x0=idle+(active+busy)*beta
    flex=movable*beta
    dom=Pairs(x0,flex)
    out=dict(x0=x0,book=locked,expected_old=active,request=d,mobile=mob,flex=movable,
             forecast_price=price,forecast_demand=demand)
    if method=='NDANE':
        r=g.nd(x0,flex,demand,price)
        x=r['x']
        shift=np.clip((x0[::2]-x[::2])/beta,0,movable)
        assert abs(x[::2]+x[1::2]-x0[::2]-x0[1::2]).max()<1e-7
        out.update(x=x,lam=r['lam'],w=np.zeros((T,6)),price=np.zeros((T,6)),shift=shift,ok=bool(r['ok']),
                   hist=r['hist'],inner_trace=r['gs_trace'],outer=r['outer'],inner=r['inner'],cycle=0,gap=0.,
                   **{k:r[k] for k in ('gamma','W','M','a','reserve_jacobian','premium') if k in r})
        return out
    trade=method=='P2P-CSM'
    assert trade or method=='P2P-Local'
    low=np.zeros_like(movable);high=movable.copy()
    old=None;old_z=None;x=x0.copy()
    it=[];trace=[];ok=True;cycle=0;gap=0
    def schedule(lam):
        return ((x0-taking(dom,lam))/beta)[::2].clip(low,high)
    for j in range(AD['outer_max']):
        rate=g.prices(x,demand,price)
        z=schedule(rate)
        req=displacement(d,z)
        if trade:
            # Move at most a proportional share of the flexible mobile pool.
            portable=displacement(mob,np.minimum(mob[::2],z*mob[::2]/np.maximum(d[::2],1e-12)))
            w,pp,load,h,adok,error=bilateral(req,cap,locked,np.minimum(req,portable),rate,beta)
            new=base+load*beta
            if len(h):
                trace.append(np.column_stack((np.full(len(h),j+1),h)))
        else:
            new=displacement(x0,z*beta)
            w=pp=np.zeros((T,6));adok=True;h=[];error=0.
        err=np.max(np.abs(new-x))
        ok=ok and adok;gap=max(gap,error)
        it.append([j+1,len(h),err,*(h[-1,1:] if len(h) else [0.,0.,0.]),int(adok),error])
        if err<=AD['outer_tol_MW']:break
        if old is not None and np.max(abs(old-new))<=AD['outer_tol_MW']:
            cycle+=1
            mid=(x+new)/2
            aux=schedule(g.prices(mid,demand,price))
            low,high=p2p.bounds(z,old_z,aux)
            old=None
        else:old=x
        old_z=z;x=new
    out.update(x=new,lam=rate,w=w,price=pp,shift=z,hist=np.asarray(it),
        inner_trace=np.vstack(trace) if trace else np.empty((0,5)),outer=len(it),
        inner=sum(len(t) for t in trace),ok=bool(ok and err<=AD['outer_tol_MW']),cycle=cycle,gap=gap)
    return out
