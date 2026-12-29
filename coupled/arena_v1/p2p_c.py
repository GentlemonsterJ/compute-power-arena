"""Experiment C, independent conditional edge coordination. P2P-CSM Inspired."""
from copy import deepcopy
from dataclasses import dataclass, asdict
import gzip
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd
from src.p2p import consensus, N, U, V
from agents import Agent
from environment import Arena, Platform, valid
from market import Bid
from planning import RULES, HERE, broadcast, fees
from run import folder, serializable, write_json
from stream import load

OUT=HERE/"outputs"/"C"
EDGES={tuple(sorted((int(i),int(j)))):e for e,(i,j) in enumerate(zip(U,V))}
TAG="p2p_inspired"
SEED=101


def packet(value, quantity, buy):
    """A private endpoint closure. Only a signed response and a veto bit leave it."""
    sign=1 if buy else -1
    def reply(intercept, h):
        q=sign*(value-intercept)/(N["reg"]+h)
        return sign*min(quantity,max(0.,q))
    def approves(price):
        return sign*(value-price)>0.
    return reply,approves


@dataclass(frozen=True)
class Edge:
    seller:int
    desired_h:float
    price:float
    commit:bool


def coordinate(owner,hours,packets):
    """All edges are exclusive alternatives, never concurrent sales."""
    edges={k:EDGES[tuple(sorted((owner,k)))] for k in packets}
    def respond(intercept,h):
        q=np.zeros_like(intercept)
        for k,(buy,sell) in packets.items():
            e=edges[k]
            q[0,owner,e]=buy[0](intercept[0,owner,e],h)
            q[0,k,e]=sell[0](intercept[0,k,e],h)
        return q,None
    result=consensus(respond,1)
    outcomes=[]
    for k,e in edges.items():
        volume=float(result["w"][0,e])*(1 if U[e]==owner else -1)
        price=float(result["p"][0,e])
        ok=(result["ok"] and price>=0 and volume>=hours-N["qty_tol"]
            and all(endpoint[1](price) for endpoint in packets[k]))
        outcomes.append(Edge(k,volume,price,bool(ok)))
    return outcomes,result["hist"],result["ok"]


class Party(Agent):
    def outsource(self,v,j):
        response=super().outsource(v,j)
        _,ask,detail=response
        if ask:self._reservation=(j.id,detail["fallback"])
        return response

    def buyer(self,r,seller):
        job,budget=self._reservation
        assert job==r.id and self.dc==r.owner
        return packet((budget-fees(r,seller,self.c))/r.hours,r.hours,True)

    def seller(self,r,opts):
        best=min(opts,key=lambda o:(round(o.cost,10),o.start))
        risk=1-self.c["delivery_hazard"]
        return packet(best.cost/(risk*r.hours),r.hours,False),best.start,best.finish


class Negotiation(Platform):
    """The platform mediates responses. It has no reference to private future clocks."""
    def __init__(self,c,seed):
        super().__init__(c,seed)
        self.histories={}
        self.records=[]

    def solicit(self,job,views,players):
        if job.id in self.seen:raise ValueError("Duplicate bilateral negotiation")
        self.seen.add(job.id)
        r=broadcast(job)
        windows={}
        endpoints={}
        self.cost={}
        for k,v in views.items():
            start=time.perf_counter()
            provisional=players[k].participation(v,r)
            if provisional:
                sell,t,finish=players[k].seller(r,provisional)
                windows[k]=(t,finish)
                endpoints[k]=(players[r.owner].buyer(r,k),sell)
            self.cost[k]=time.perf_counter()-start
        if not endpoints:return r,(),(),{}
        agreements,hist,ok=coordinate(r.owner,r.hours,endpoints)
        self.histories[r.id]=hist
        bids=[];diagnostics={}
        for edge in agreements:
            k=edge.seller
            row=dict(job_id=r.id,buyer=r.owner,required_h=r.hours,**asdict(edge),
                     converged=ok,iterations=len(hist),primal=hist[-1,1],dual=hist[-1,2],spread=hist[-1,3])
            self.records.append(row)
            diagnostics[k]=row.copy()
            if edge.commit:
                b=Bid(k,edge.price,*windows[k],r.gpu,r.hours)
                assert valid(b,r,views[k],self.c)
                bids.append(b)
        # The owner later chooses at most one offer by landed cost, exactly as in Arena.
        return r,tuple(endpoints),tuple(bids),diagnostics


def build(s):
    agents=[Party(i,"cost","hybrid",deepcopy(RULES),s.meta["seed"]) for i in range(4)]
    a=Arena(s,agents=agents,mode="hybrid")
    a.platform=Negotiation(a.c,a.seed)
    return a


def simulate(ds,w):
    cfg=RULES["real"]
    path=OUT/f"{ds}_{w}h"/str(SEED)
    path.mkdir(parents=True,exist_ok=True)
    s=load(ds,SEED,w,cfg["offset"],cfg["tail"])
    a=build(s)
    summary,c,j,h=a.run()
    records=a.platform.records
    settled={(row.job_id,row.executor) for row in j.itertuples() if row.outsourced}
    for row in records:
        row["chosen"]=(row["job_id"],row["seller"]) in settled
    assert sum(r["chosen"] for r in records)==len(settled)==summary["wins"]
    assert all(not r["chosen"] or r["commit"] for r in records)
    assert len(j)==len(s.jobs)
    key=dict(dataset=ds,hours=w,seed=SEED,case=TAG,pricing="hybrid",
             order_hash=hashlib.sha256(repr(s.jobs).encode()).hexdigest())
    meta=dict(**key,**summary,slips=int(j.promise_slip.sum()),negotiations=len(a.platform.histories),
              alternatives=len(records),partial=sum(0.0001<x["desired_h"]<x["required_h"]-N["qty_tol"] for x in records),
              agreements=sum(x["commit"] for x in records),
              failed_negotiations=len({x["job_id"] for x in records if not x["converged"]}))
    write_json(path/"meta.json",dict(run=meta,source=s.meta,consensus=N))
    pd.DataFrame(records).to_csv(path/"edges.csv",index=False)
    np.savez_compressed(path/"admm.npz",**a.platform.histories)
    c.to_csv(path/"centers.csv",index=False)
    j.to_parquet(path/"jobs.parquet",index=False)
    np.savez_compressed(path/"grid.npz",**h)
    pd.DataFrame(a.hour_log).to_csv(path/"earnings.csv",index=False)
    pd.DataFrame(a.changes,columns=["job_id","dc","time","old","new","reason","event","expected_saving"]).to_csv(path/"replans.csv",index=False)
    with gzip.open(path/"rounds.jsonl.gz","wt") as f:
        for row in a.rounds:
            print(json.dumps(serializable(row),allow_nan=False),file=f)
    print(ds,len(j),summary["asked"],summary["wins"],meta["negotiations"],flush=True)


def compare(ds,w):
    paths=[folder((ds,w,SEED,"no_trade")),OUT/f"{ds}_{w}h"/str(SEED),folder((ds,w,SEED,"adaptive"))]
    rows=[];tables=[];ref=None;signature=None
    for path in paths:
        m=json.loads((path/"meta.json").read_text())
        row=m["run"]
        rows.append(row)
        c=pd.read_csv(path/"centers.csv")
        tables.append(c.assign(case=row["case"],dataset=ds,hours=w,seed=SEED))
        with np.load(path/"grid.npz") as grid:
            exo=grid["base"],grid["rrp"]
        j=pd.read_parquet(path/"jobs.parquet")
        frozen=j["job_id owner arrival gpu_type gpu earliest est actual due hard customer delay_penalty_rate termination_penalty input_data_size output_data_size transferable".split()]
        if ref is None:
            ref=frozen
            signature=(row["order_hash"],row["pricing"],m["source"])
            baseline=exo
        else:
            pd.testing.assert_frame_equal(ref,frozen)
            assert signature==(row["order_hash"],row["pricing"],m["source"])
            for a,b in zip(baseline,exo):np.testing.assert_array_equal(a,b)
    return rows,tables


if __name__=="__main__":
    tasks=[(d,RULES["real"]["hours"]*(1 if d=="kestrel" else 2)) for d in RULES["real"]["datasets"]]
    if "compare" not in sys.argv:
        for ds,w in tasks:simulate(ds,w)
    if "simulate" not in sys.argv:
        rows=[];tables=[]
        for ds,w in tasks:
            a,b=compare(ds,w)
            rows.extend(a);tables.extend(b)
        df=pd.DataFrame(rows)
        df.to_csv(OUT/"summary.csv",index=False)
        pd.concat(tables).to_csv(OUT/"centers.csv",index=False)
        print(df[["dataset","case","asked","wins","profit","coverage","on_time_pct","electricity"]].to_string(index=False))
