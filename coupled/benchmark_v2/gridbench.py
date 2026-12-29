"""B75 rolling benchmark: linear IEEE 33 bus network + firm connections.

All powers in MW. Identical physical supply and ex-post prices for every method.
See GRID.md for the cost problem, best responses and meaning of the counters.
"""
from pathlib import Path
from itertools import product
import json
import numpy as np
if __package__:
    from .legacy.grid import C, Radial
    from .legacy.ndane import Pairs, gs, coordinate
else:
    from legacy.grid import C, Radial
    from legacy.ndane import Pairs, gs, coordinate

CFG = json.loads((Path(__file__).parent/'configs/gridbench.json').read_text())
REST = tuple(np.flatnonzero(np.arange(4) != i) for i in range(4))
SUBSETS = np.asarray(list(product((0.,1.), repeat=4)))
TOL = CFG['ieee33_safety_tolerance']


class Grid:
    """The 32 IEEE branches, one upstream intertie and four local service limits."""
    def __init__(self, idle, beta, cap):
        self.idle = np.array(idle, dtype=float)
        inc = np.asarray(beta) * np.asarray(cap)
        if inc.shape != (4,) or np.min(inc) <= 0 or np.min(self.idle) <= 0:
            raise ValueError('four positive center sizes and idle loads required')
        self.full = self.idle + inc
        self.g = Radial()
        self.buses = self.g.b+1
        self.firm = self.idle + CFG['branch_firm_fraction']*inc
        self.shared = self.idle.sum()+CFG['shared_firm_fraction']*inc.sum()
        self.qcap = self.firm.sum()-self.shared
        self.lcap = self.full-self.firm
        self.k0 = CFG['shared_premium_at_rating_AUD_MWh']/self.qcap
        self.k = CFG['branch_premium_at_rating_AUD_MWh']/self.lcap
        # At full shared dispatch, even an idle DC can consume its entire reserve.
        if not (0<self.shared<self.firm.sum() and
                np.all(self.k0*self.qcap/self.k <= np.minimum(self.lcap,self.idle))):
            raise ValueError('unsupported reserve merit order')
        # Precompute all affine candidates for the common import shadow price.
        self.inv = 1./(1/self.k0 + SUBSETS @ (1/self.k))
        self.coef = SUBSETS*self.inv[:,None]
        self.intercept = ((1.-SUBSETS) @ self.firm - self.shared)*self.inv
        self.params = dict(C['nd'],eps=CFG['gs_tolerance_MW'],outer_eps=TOL,
                           outer_max=CFG['max_outer'])
        self.spec = dict(buses=self.buses.tolist(),shared_firm_mw=float(self.shared),
                         branch_firm_mw=self.firm.tolist(),shared_reserve_mw=float(self.qcap),
                         branch_reserve_mw=self.lcap.tolist(),
                         shared_slope=float(self.k0),branch_slopes=self.k.tolist())

    def _shadow(self, x):
        candidates = x @ self.coef.T + self.intercept
        h = np.maximum(0.,candidates.min(axis=-1))
        premium = np.maximum((x-self.firm)*self.k,h[...,None])
        return h,premium

    def prices(self,x,d,p):
        """Forecast margin. The background load enjoys a priority import entitlement."""
        return np.asarray(p)[...,None] + self._shadow(np.asarray(x))[1]

    def _base(self,d):
        total = np.asarray(d)*C['base33_MW_at_10000']/10000
        return total,total[:,None]*self.g.dist

    def clear(self,x,d,p):
        """Vectorized KKT solution. No task or meter is clipped."""
        x,d,p=map(lambda z: np.asarray(z,dtype=float),(x,d,p))
        if x.shape!=(len(d),4) or p.shape!=d.shape or not np.all(np.isfinite(x)):
            raise ValueError('invalid grid dimensions or power')
        if x.min() < -TOL or (x-self.full).max()>TOL:
            raise ValueError('power outside physical site ratings')
        total,base=self._base(d)
        h,premium=self._shadow(x)
        common=h/self.k0
        local=premium/self.k
        imports=x-local
        utility=total+imports.sum(1)-common
        f0,v0=self.g.network(base,x)
        f,v=self.g.network(base,imports)
        limits=np.column_stack((np.broadcast_to(self.g.limits,f.shape), total+self.shared,
                                np.broadcast_to(self.firm,x.shape)))
        before=np.column_stack((f0,total+x.sum(1),x))
        final=np.column_stack((f,utility,imports))
        ratio=abs(before)/limits
        actual=abs(final)/limits
        if (np.max(actual)>1.+TOL or np.min(v)<self.g.lo-TOL or np.max(v)>self.g.hi+TOL
            or np.max(local-self.lcap)>TOL or np.max(common-self.qcap)>TOL
            or np.min(utility)<-TOL):
            raise ArithmeticError('Physical grid infeasible after reserve dispatch')
        backup=common+local.sum(1)
        if np.max(abs(utility+backup-total-x.sum(1)))>TOL:
            raise ArithmeticError('power balance')
        # Linear opportunity cost of all MWh supplied plus quadratic reserve cost.
        cost=(total+x.sum(1))*p + .5*(self.k0*common**2+(local**2)@self.k)
        return dict(price=p[:,None]+premium,base=total,ratio=ratio,actual_ratio=actual,
                    backup=backup,limits=limits,flow=before,actual_flow=final,voltage=v,
                    pre_voltage=v0,common=common,local=local,utility=utility,cost=cost)

    def _segments(self,x,i):
        """Price as a continuous piecewise affine function of site i's MW.

        Sort other sites by their branch scarcity levels. Between consecutive
        thresholds, exactly the first j (j=0..3) can supply marginal reserve.
        """
        other=REST[i]
        rival=x[:,other]
        sat=np.maximum(0.,rival-self.firm[other])*self.k[other]
        order=sat.argsort(axis=1)
        idx=other[order]
        th=np.take_along_axis(sat,order,axis=1)
        zero=np.zeros((len(x),1))
        diff=np.take_along_axis(rival-self.firm[other],order,axis=1)
        const=(self.firm.sum()-self.firm[i]-self.shared)+np.column_stack(
            (zero,np.cumsum(diff,axis=1)))
        den=1/self.k0+1/self.k[i]+np.column_stack((zero,np.cumsum(1/self.k[idx],axis=1)))
        left=np.column_stack((zero,th))*den-const
        right=np.column_stack((th,np.full_like(zero,np.inf)))*den-const
        # Where site i itself hits its cap, its own marginal reserve takes over.
        cross=(const+self.firm[i]*den*self.k[i])/(den*self.k[i]-1.)
        start_local=np.maximum(self.firm[i],cross.min(axis=1,keepdims=True))
        start_common=self.shared-np.minimum(rival,self.firm[other]).sum(1,keepdims=True)
        lo=np.column_stack((zero,left,start_local))
        hi=np.column_stack((np.minimum(start_common,self.firm[i]),np.minimum(right,cross),
                            np.full_like(zero,np.inf)))
        slope=np.column_stack((zero,1/den,np.full_like(zero,self.k[i])))
        intercept=np.column_stack((zero,const/den,np.full_like(zero,-self.firm[i]*self.k[i])))
        return lo,hi,slope,intercept

    def _best(self,x,i,dom,linear,diag):
        """Global unilateral minimum of each pair, including all scarcity kinks."""
        lo,hi,b,c=self._segments(x,i)
        b=b+diag[:,None]
        c=c+linear[:,None]
        A=dom.x0[::2,i,None,None]
        B=dom.x0[1::2,i,None,None]
        lb=np.maximum(0.,np.maximum(A-hi[::2,:,None],lo[1::2,None,:]-B))
        ub=np.minimum(dom.flex[:,i,None,None],np.minimum(A-lo[::2,:,None],hi[1::2,None,:]-B))
        m=b[::2,:,None]; n=b[1::2,None,:]
        r=c[::2,:,None]; s=c[1::2,None,:]
        z=(2*(m*A-n*B)+r-s)/np.maximum(2*(m+n),1.e-100)
        z=np.maximum(0.,np.clip(z,lb,ub))
        val=(r+m*(A-z))*(A-z)+(s+n*(B+z))*(B+z)
        ok=(lb<=ub+1.e-14)
        val[~ok]=np.inf
        if not np.all(ok.any(axis=(1,2))):
            raise ArithmeticError('uncovered feasible scheduling interval')
        idx=val.reshape(len(A),-1).argmin(axis=1)
        shift=z.reshape(len(A),-1)[np.arange(len(A)),idx]
        out=np.empty(len(x))
        out[::2]=A[:,0,0]-shift
        out[1::2]=B[:,0,0]+shift
        return out

    def _gs(self,dom,a,g):
        """Original Gauss-Seidel order and adaptive damping, with exact reserve costs."""
        sizes=dom.x0.copy()
        sizes[1::2]+=dom.flex
        if np.all(sizes<=self.firm) and np.all(sizes.sum(1)<=self.shared):
            return gs(dom,a,g,params=self.params)
        var=dom.flex.max(axis=0)>0
        hist=[];cfg=self.params
        damp=cfg['damp']
        x=np.zeros_like(a,dtype=float)
        for k in range(cfg['max']):
            old=x.copy()
            for i in range(4):
                if not var[i]:
                    x[:,i]=dom.x0[:,i]
                    continue
                diag=g[:,i,i]
                linear=a[:,i]+np.einsum('ij,ij->i',g[:,i],x)-diag*x[:,i]
                best=self._best(x,i,dom,linear,diag)
                if k==0:
                    x[:,i]=best
                else:
                    x[:,i]+=damp*(best-x[:,i])
            diff=np.max(abs(x-old))
            hist.append(diff)
            if diff<cfg['eps']:
                break
            if k:
                damp=np.clip(damp*(.6 if diff>hist[-2] else 1.1),cfg['damp_min'],cfg['damp_max'])
        return x,np.asarray(hist)

    def nd(self,x0,flex,d,p):
        """Nested adaptive NDANE. Original IEEE-33 W and M act on intended gross flows.
        New connection limits are covered separately by priced generation recourse.
        """
        _,base=self._base(d)
        grid=self.g; cfg=self.params
        dom=Pairs(np.asarray(x0,float),np.asarray(flex,float))
        if (dom.flex.min() < -TOL or (dom.x0-self.full).max()>TOL or
                (dom.x0[1::2]+dom.flex-self.full).max()>TOL or
                (dom.x0[::2]-dom.flex).min() < -TOL):
            raise ValueError('invalid pair domain')
        w=np.full((len(x0),32),cfg['W'])
        m=np.full((len(x0),33),cfg['M'])
        hist=[];traces=[]
        for j in range(cfg['outer_max']):
            a,g=grid.params(base,np.asarray(p),w,m)
            x,inner=self._gs(dom,a,g)
            f,v=grid.network(base,x)
            df,dv=grid.violation(f,v)
            hist.append([j+1,len(inner),inner[-1],df.max(),dv.max(),w.max(),m.max()])
            traces.append(np.column_stack((np.full(len(inner),j+1),np.arange(1,len(inner)+1),inner)))
            secure=max(df.max(),dv.max())<cfg['outer_eps']
            if secure or j+1==cfg['outer_max']:
                break
            w*=1.+cfg['alphaP']*df/grid.limits
            m*=1.+cfg['alphaV']*dv/(grid.hi-grid.lo)
        h,premium=self._shadow(x)
        # gamma covers the original feeder. Derivative of the added reserve price
        # piece, away from ties, reported separately.
        free=h[:,None]>self.k*(x-self.firm)
        den=1/self.k0+free@(1/self.k)
        jac=(free[:,:,None]*free[:,None,:])*((h>0)/den)[:,None,None]
        jac+=(~free)[:,:,None]*np.eye(4)*self.k
        lam=coordinate(a,g,x)+premium
        return dict(x=x,lam=lam,ok=bool(secure and inner[-1]<cfg['eps']),
                    outer=len(hist),inner=sum(len(z) for z in traces),hist=np.array(hist),
                    gs_trace=np.vstack(traces),gamma=g,reserve_jacobian=jac,W=w,M=m,a=a,
                    secure=bool(secure),premium=premium)
