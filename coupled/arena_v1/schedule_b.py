"""B. Matched local execution sites. Public signals, private discrete-start responses."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import hashlib
from itertools import product
import math
import numpy as np
import pandas as pd

from src.ndane import gs, taking, coordinate
from agents import Agent
from environment import Arena
from planning import (RULES, HERE, EPS, starts, forecasts, overlap, penalty, calendar, feasible)
from power import Power
from stream import load

OUT = HERE / "outputs" / "B"
TAKING = "Price-Taking"
ND = "NDANE-Inspired"
H = 50  # 24 h start search + up to 24 h prediction + coverage for fractional hours
PARAMS = dict(damp=1., damp_min=1., damp_max=1., eps=1.e-12, max=30)


class Posted:
    """Both arms have the same baseline price-taking schedule at initial arrival."""
    def __init__(self):
        self.net = Power("hybrid")

    def prices(self, profiles, demand, external):
        reference = self.net.prices(profiles[0], demand, external)
        return np.broadcast_to(reference, profiles.shape)


@dataclass
class Menu:
    # Never passed to a competing agent. The coordinator calls a private response.
    x: np.ndarray
    penalty_cost: np.ndarray
    times: np.ndarray
    job: str | None = None
    old: float = math.inf
    index: int = 0

    def response(self, linear, quad):
        costs = self.penalty_cost + self.x @ linear + .5*(self.x**2) @ quad
        # Keep the incumbent when costs tie. All candidates are whole-order schedules.
        k = int(np.argmin(costs))
        if costs[k] < costs[self.index]-1.e-12:
            self.index = k
        return self.x[self.index].copy()


def private_menu(v, c):
    """Use only this DC's view. No cross-site identifiers or costs are published."""
    h, _, _, baseline = forecasts(v,c,H)
    own = baseline[:,v.dc]
    jobs = {j.id:j for j in v.contracts}
    pending = [s for s in v.slots if not s.running and not s.firm]
    # Rotate a finite coordination budget. Give currently unplanned requests priority.
    if pending:
        k = math.floor(v.now)%len(pending)
        pending = sorted(pending[k:]+pending[:k],key=lambda s:np.isfinite(s.start))
    for sl in pending:
        j = jobs[sl.id]
        others = replace(v,slots=tuple(s for s in v.slots if s.id!=j.id))
        menu = starts(others,j,c,False)
        if not menu:
            continue
        # Preserve an unsampled incumbent if it remains physically and contractually feasible.
        original = max(sl.start,v.now)
        if (np.isfinite(original) and original+j.est <= j.hard and
                feasible(original,j.est,calendar(others.slots,v.capacity,j.gpu))):
            menu = [original]+[t for t in menu if abs(t-original)>EPS]
        if len(menu)==1 and abs(menu[0]-sl.start)<EPS:
            continue
        a = np.array(menu)
        if (a+j.est).max()>h[-1]+1+EPS:
            raise ValueError("Enlarge the common prediction horizon")
        _,_,_,prior = forecasts(others,c,H)
        x = prior[:,v.dc] + j.gpu*v.beta*overlap(a,a+j.est,h)
        loss = np.array([penalty(j,t+j.est) for t in a])
        return Menu(x,loss,a,j.id,sl.start)
    return Menu(own[None,:],np.zeros(1),np.zeros(1))


class PrivateResponses:
    def __init__(self, menus):
        self.menus = menus

    def response(self,i,linear,quad):
        # Per-site signal only. No other site's x, menu or job enters this call.
        return self.menus[i].response(linear,quad)


def solve(menus, alpha, gamma, method):
    agents=PrivateResponses(menus)
    initial=np.column_stack([m.x[0] for m in menus])
    if method==TAKING:
        x=taking(agents,coordinate(alpha,gamma,initial))
        return x,np.array([np.max(np.abs(x-initial))])
    if method!=ND:
        raise ValueError(method)
    return gs(agents,alpha,gamma,start=initial,params=PARAMS)


def public_curve(net,d,r,anchor):
    """Marginal-price sensitivity at a fixed public reference forecast."""
    x=np.full((len(r),4),anchor)
    step=1.e-4
    perturb=step*np.eye(4)[:,None,:]
    price=net.prices(np.concatenate((x[None],x+perturb,x-perturb)),d,r)
    gamma=((price[1:5]-price[5:])/(2*step)).transpose(1,2,0)
    return price[0]-np.einsum('tij,tj->ti',gamma,x),gamma


class ScheduleArena(Arena):
    def __init__(self,s,method):
        super().__init__(s,"local","hybrid",detail=False)
        for a in self.players:
            a.grid = Posted()
        self.method=method
        self.coord=[]

    def replan(self,reason,event_id=None):
        assert reason=="hour" and not self.platform.seen
        if not any(self.pending):
            return
        menus=[private_menu(self.view(i),self.c) for i in range(4)]
        # The publicly released history is identical for all. Only the coordinator
        # receives trial power trajectories and issues price signals.
        history={t:(d,r) for t,d,r,_ in self.closed}
        base=[history.get(int(self.now)-24+u%24,(self.c["cold_demand"],self.c["cold_price"]))
              for u in range(H)]
        d,r=np.array(base).T
        alpha,gamma=public_curve(self.power,d,r,self.c["forecast_other_mw"][self.s.gpu_type])
        x,hist=solve(menus,alpha,gamma,self.method)
        error=float(np.max(abs(coordinate(alpha,gamma,x)-self.power.prices(x,d,r))))
        self.coord.append(dict(hour=self.now,rounds=len(hist),residual=hist[-1],
            converged=(hist[-1]<PARAMS["eps"] if self.method==ND else None),
            flexible_sites=sum(len(m.times)>1 for m in menus),linearization_error=error,
            choices=sum(len(m.times) for m in menus),max_gamma=np.abs(gamma).max()))
        for i,m in enumerate(menus):
            self.evaluations[i]+=1
            if m.job is not None and abs(m.times[m.index]-m.old)>EPS:
                self.move(self.pending[i][m.job],float(m.times[m.index]),"hour",None,None)


def pair(task):
    dataset,seed=task
    cfg=RULES["real"]
    hours=cfg["hours"]*(2 if dataset=="alibaba" else 1)
    s=load(dataset,seed,hours,cfg["offset"],cfg["tail"])
    path=OUT/dataset/str(seed)
    path.mkdir(parents=True,exist_ok=True)
    result=[]
    for method in (TAKING,ND):
        env=ScheduleArena(s,method)
        summary,c,j,h=env.run()
        assert not j.asked.any() and (j.owner==j.executor).all() and not j.outsourced.any()
        assert not j.service.any() and not j.inquiry.any()
        fixed=j[["job_id","arrival","owner","executor","actual","est","due","hard","customer","service"]]
        if method==TAKING:
            reference=fixed.copy()
            start=j.start.copy()
        else:
            pd.testing.assert_frame_equal(reference,fixed)
        coord=pd.DataFrame(env.coord)
        k=path/method
        k.mkdir(exist_ok=True)
        coord.to_csv(k/"coord.csv",index=False)
        c.to_csv(k/"centers.csv",index=False)
        j.to_parquet(k/"jobs.parquet",index=False)
        np.savez_compressed(k/"grid.npz",**h)
        result.append(dict(dataset=dataset,seed=seed,method=method,hours=hours,
                           changed_start=int((abs(start.fillna(-1)-j.start.fillna(-1))>EPS).sum()),
                           fingerprint=hashlib.sha256(fixed.to_csv(index=False).encode()).hexdigest(),
                           solves=len(coord),flexible_periods=int((coord.flexible_sites>0).sum()),
                           iterations=coord.rounds.sum(),max_error=coord.linearization_error.max(),
                           nonconverged=(int((~coord.converged).sum()) if method==ND else np.nan),**summary))
    return result


def main():
    cfg=RULES["real"]
    OUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        results=pd.DataFrame([r for rows in pool.map(pair,product(cfg["datasets"],cfg["seeds"])) for r in rows])
    results.to_csv(OUT/"runs.csv",index=False)
    assert (results.groupby(["dataset","seed"]).fingerprint.nunique()==1).all()
    cols=["profit","electricity","coverage","on_time_pct","peak","deferred_pct","changed_start","iterations"]
    print(results.groupby(["dataset","method"])[cols].mean().to_string())
    p=results.pivot(index=["dataset","seed"],columns="method",values=cols)
    d=p.xs(ND,axis=1,level=1)-p.xs(TAKING,axis=1,level=1)
    d.to_csv(OUT/"paired_delta.csv")
    print(d.to_string())


if __name__=="__main__":
    main()
