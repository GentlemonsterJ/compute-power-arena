"""Shared feeder and bilateral clearing. The solver never accepts individual future jobs."""
import ctypes as ct
import numpy as np
from src.grid import C
from src.p2p import N as AD
from src.workload import forecast
from src.ndane import Pairs,coordinate
from inputs_sg import CFG,ROOT

def shadow(x,F,kappa):
    # KKT dual of the minimum deferral cost redispatch.
    return kappa*np.maximum(0., x.sum(axis=1)-F)

def confirm(x,floor,F,kappa):
    if np.max(floor-x)>1e-8 or np.max(floor.sum(1)-F)>1e-9:
        raise ValueError('Infeasible immutable reservations')
    extra=np.maximum(x-floor,0.)
    c=np.maximum(x.sum(1)-F,0.)
    cut=extra*(c/np.maximum(extra.sum(1),1e-30))[:,None]
    confirmed=x-cut
    mu=c*kappa
    assert np.max(confirmed.sum(1)-F)<=1e-9 and np.min(confirmed-floor)>-1e-8
    return confirmed,mu,cut

def _kernel(val,buy,sell,fee,ask):
    # Four-center kernel with optional seller premium built under shared_grid, not under src/.
    global batch
    if 'batch' not in globals():
        batch=ct.CDLL(str((ROOT/'admm.so').resolve())).batch
        batch.argtypes=([ct.c_int]*2+[ct.c_double]*5+[np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')]*7)
    t=len(val)
    hist=np.empty((AD['limit'],4))
    q=np.empty((t,6));p=np.empty_like(q)
    n=batch(t,AD['limit'],AD['rho'],AD['reg'],fee,AD['tol'],AD['qty_tol'],
            *[np.ascontiguousarray(y,dtype=float) for y in (val,buy,sell,ask)],q,p,hist)
    return q,p,hist[:n].copy()

def generic(val,buy,sell,fee,ask):
    """Dual consensus on the complete communication graph of N centers."""
    t,n=val.shape
    i,j=np.triu_indices(n,1)
    k=np.arange(len(i))
    mu=np.zeros((t,n,len(i)))
    z=np.zeros_like(mu)
    rho=AD['rho'];deg=2*(n-1)
    h=1/(rho*deg)
    hist=[]
    for step in range(AD['limit']):
        inter=((n-2)*mu+mu.sum(1,keepdims=True)-z/rho)/deg
        def prox(u):
            y=val[:,u]-inter[:,u,k]
            return ((np.maximum(y-fee,0)+np.minimum(y+ask[:,u],0))/(AD['reg']+h)).clip(-sell[:,u],buy[:,u])
        a=prox(i);b=prox(j)
        inter[:,i,k]+=a*h;inter[:,j,k]+=b*h
        z+=rho*(n*inter-inter.sum(1,keepdims=True))
        h1=np.max(abs(a+b));h2=np.max(np.linalg.norm(inter-mu,axis=2));h3=np.ptp(inter,axis=1).max()
        mu=inter
        hist.append([step+1,h1,h2,h3])
        if h1<=AD['qty_tol'] and max(h2,h3)<=AD['tol']:break
    return (a-b)/2,mu.mean(1),np.array(hist)

def shift(d,z):
    a=d.copy()
    a[::2]-=z
    a[1::2]+=z
    return a

def schedule(dom,price,F,kappa):
    """Price-taking response by pair. Bisect the scalar moving MW per block.
    Equality of the two prices permits any feasible split. Clear ties pro rata.
    """
    y=dom.x0
    a=y[::2].sum(1);b=y[1::2].sum(1)
    flex=dom.flex
    diff=price[::2]-price[1::2]
    # Accommodate tiny node-specific differences by priority in the price spread.
    order=np.argsort(-diff,axis=1,kind='stable')
    sorted_f=np.take_along_axis(flex,order,axis=1)
    before=sorted_f.cumsum(1)-sorted_f
    def incentive(z):
        return kappa*(np.maximum(a[:,None]-z-F,0)-np.maximum(b[:,None]+z-F,0))
    lo=np.zeros(len(a));hi=flex.sum(1)
    if np.isinf(F) or kappa==0:
        return np.where(diff>0,flex,0.),0
    # Merit order solves the same midpoint condition even for unequal prices.
    gains=np.take_along_axis(diff,order,axis=1)
    l=before.copy();h=before+sorted_f
    for _ in range(32):
        mid=.5*(l+h)
        keep=gains+incentive(mid)>0
        l=np.where(keep,mid,l);h=np.where(keep,h,mid)
    z=(l-before).sum(1)
    chosen=np.minimum(sorted_f,np.maximum(z[:,None]-before,0))
    resp=np.take_along_axis(chosen,np.argsort(order,axis=1),axis=1)
    tied=np.ptp(diff,axis=1)<1e-8
    resp[tied]=flex[tied]*(z[tied]/np.maximum(hi[tied],1e-20))[:,None]
    resp[resp<1e-12]=0
    return resp,32

def bilateral(req,mobile,book,cap,beta,rate,access,ask,sellfactor):
    # As in the batch adaptation, each side enforces only its local budget.
    t,n=req.shape
    i,j=np.triu_indices(n,1)
    spare=np.maximum(cap-book-req,0)
    excess=np.maximum(req+book-cap,0)
    sell=np.minimum(AD['edge_cap'],spare/(n-1))*access*sellfactor
    buy=np.minimum(AD['edge_cap'],np.where(excess>0,np.minimum(excess,mobile),mobile)/(n-1))*access
    val=np.where(excess>0,AD['queue_value'],rate*beta)
    fee=C['aud_GB']*AD['gb_per_h']
    ask=np.broadcast_to(ask,val.shape)
    assert np.min(ask)>=0
    upper=np.minimum(buy[:,i],sell[:,j]);lower=-np.minimum(buy[:,j],sell[:,i])
    idx=np.where(((upper>0)|(lower<0)).any(1))[0]
    w=np.zeros((t,n,n));p=np.zeros_like(w)
    hist=np.zeros((1,4))
    gap=0.
    if len(idx):
        run=_kernel if n==4 else generic
        q,pr,hist=run(val[idx],buy[idx],sell[idx],fee,ask[idx])
        q=q.clip(lower[idx],upper[idx])
        diff=val[idx][:,i]-val[idx][:,j]
        opt=((np.maximum(diff-fee-ask[idx][:,j],0)+np.minimum(diff+fee+ask[idx][:,i],0))/(2*AD['reg'])).clip(lower[idx],upper[idx])
        gap=np.max(abs(q-opt)) # diagnostic, never copied into a decision
        w[idx[:,None],i,j]=q
        w[idx[:,None],j,i]=-q
        p[idx[:,None],i,j]=pr
        p[idx[:,None],j,i]=pr
    busy=book+np.minimum(cap-book,req-w.sum(2))
    assert np.min(busy)>-1e-8 and np.max(busy-cap)<1e-8
    return dict(w=w,p=p,busy=busy,ad=hist,gap=gap,offer=val+ask,sell=sell,buy=buy)

def plan(g,s,book,floor,past,base,price,F,method,policy=None):
    """Solve an independent 24 h plan. Optional policy is used only for paired probes."""
    from nd_shared import solve_nd
    cap=s.cap;beta=s.beta;idle=s.idle
    n=len(cap)
    policy=policy or {}
    d,mob,busy,flex=forecast(past,cap,book)
    flex*=policy.get('flex',np.ones(n))
    base_plan=idle+beta*(book+busy)
    dom=Pairs(base_plan,flex*beta)
    wgt=np.full((24,32),C['nd']['W']);mgt=np.full((24,33),C['nd']['M'])
    a,G=g.params(base,price,wgt,mgt)
    feedback=method in ('S3','S4','ND')
    trade=method in ('S2','S4')
    k=s.kappa if feedback else 0.
    f0=F if feedback else np.inf
    ext=np.tile(price[:,None],(1,n))
    shift_cost=policy.get('shift_cost',0.)
    no_line=coordinate(a,G,base_plan) if feedback else ext
    W=np.zeros((24,n,n))
    r=dict(w=W,p=W.copy(),ad=np.zeros((1,4)),gap=0.,offer=np.zeros_like(ext),sell=np.zeros_like(ext),buy=np.zeros_like(ext))
    it=0;ok=True;err=0.;history=[];inner=0;trade_ok=True
    draft=base_plan.copy()
    if method=='ND':
        res=solve_nd(g,base,price,dom,F,s.kappa)
        x=res['x']
        z=(base_plan[::2]-x[::2])/beta
        wgt,mgt,G=res['w'],res['m'],res['g']
        ok=res['converged']
        it=len(res['hist']);inner=int(res['hist'][:,1].sum())
        err=res['hist'][-1,2]
        history=res['hist']
        rate=res['lam']
    else:
        # Forecast local offers first, then the intra-pair price response.
        # Agreements only redistribute the residual after this time decision.
        shifts,bsteps=schedule(dom,no_line+shift_cost,f0,k)
        z=shifts/beta
        req=shift(d,z)
        local=shift(base_plan,shifts)
        x=local
        rate=no_line+shadow(local,f0,k)[:,None]
        if trade:
            hi=np.full(24,k*(float(s.cap@beta)))
            lo=np.zeros(24)
            mu=np.zeros(24)
            access=policy.get('access',np.ones(n))
            ask=policy.get('ask',np.zeros(n))
            sell=policy.get('sellfactor',np.ones(n))
            old=x.copy()
            # Each midpoint is a distributed re-quote, not the centralized optimum.
            for step in range(CFG['tariff_max']):
                loc=coordinate(a,G,old) if feedback else ext
                rate=loc+mu[:,None]
                r=bilateral(req,np.minimum(req,mob),book,cap,beta,rate,access,ask,sell)
                x=idle+beta*r['busy']
                if step==0:draft=x.copy()
                implied=shadow(x,f0,k)
                residual=implied-mu
                err=np.max(np.abs(residual))
                it=step+1
                inner+=int(r['ad'][-1,0])
                trade_ok&=bool(r['ad'][-1,1]<=AD['qty_tol'] and np.max(r['ad'][-1,2:])<=AD['tol'])
                history.append([it,r['ad'][-1,0],err,*r['ad'][-1,1:],r['gap']])
                if err<=CFG['tariff_tolerance']:break
                if step==0:
                    # Try the exact revised tariff before opening a bracket.
                    mu=implied
                else:
                    lo=np.where(residual>0,mu,lo);hi=np.where(residual<0,mu,hi)
                    proposal=np.clip(implied,lo,hi)
                    stuck=(proposal<=lo+1e-12)|(proposal>=hi-1e-12)
                    mu=np.where(abs(residual)<=CFG['tariff_tolerance'],mu,np.where(stuck,(hi+lo)/2,proposal))
                old=x
            ok=trade_ok and err<=CFG['tariff_tolerance']
        else:
            it=1;inner=bsteps
            history=[[1,inner,0.,0.,0.,0.,0.]]
    # Record the unprojected, complete submission, including endogenous response.
    confirmed,dual,cut=confirm(x,floor,F,s.kappa)
    delay=np.zeros_like(x)
    delay[::2]=np.maximum(z,0.)
    active=x.sum(1)>F+CFG['tol_mw']
    # Strict test of feasibility within the remaining forward/backward pair moves.
    mx=np.minimum.reduce([np.maximum(0,flex-z)*beta,np.maximum(0,x[::2]-floor[::2]),
                          np.maximum(0,idle+cap*beta-x[1::2])]).sum(1)
    back=np.minimum.reduce([np.maximum(0,z)*beta,np.maximum(0,x[1::2]-floor[1::2]),
                            np.maximum(0,idle+cap*beta-x[::2])]).sum(1)
    lack=np.maximum(-back,x[::2].sum(1)-F)>np.minimum(mx,F-x[1::2].sum(1))+1e-9
    flow,v=g.network(base,confirmed)
    df,dv=g.violation(flow,v)
    if max(df.max(),dv.max())>1e-9:
        raise ValueError('Original grid unsafe after clearing. No automatic physical relaxation.')
    return dict(x=x,confirmed=confirmed,delay=delay,w=r['w'],p=r['p'],shadow=dual,cut=cut,
                offer=r['offer'],sell=r['sell'],buy=r['buy'],draft=draft,rate=rate,
                floor=floor,book=book,unshifted=base_plan,flex=np.repeat(flex,2,0),
                gamma=G,W=wgt,M=mgt,inner=inner,outer=it,ok=bool(ok),trade_ok=trade_ok,
                impossible=bool(lack.any()),correct=active,residual=err,hist=np.asarray(history),gap=r['gap'])
