"""Bilateral ADMM bounds, parity on opposite orientations and whole-job gate."""
from types import SimpleNamespace

import numpy as np
import pytest

from p2p_c import build, coordinate, packet
from src.p2p import N
from stream import Job


@pytest.mark.parametrize("buyer,seller",[(0,3),(3,0),(2,1)])
def test_direction_and_partial_rejection(buyer,seller):
    for willingness,marginal,H in [(1.,.10,1.),(.2,.1,2.),(.1,.3,2.)]:
        pairs={seller:(packet(willingness,H,True),packet(marginal,H,False))}
        (edge,),hist,ok=coordinate(buyer,H,pairs)
        analytic=np.clip((willingness-marginal)/(2*N["reg"]),0.,H)
        assert ok and abs(edge.desired_h-analytic)<.001
        assert edge.commit==(analytic==H)
        assert hist[-1,1]<=N["qty_tol"] and max(hist[-1,2:])<=N["tol"]
        if edge.commit:assert marginal<edge.price<willingness
        if 0<analytic<H:assert abs(edge.price-(willingness+marginal)/2)<.001


def test_single_commitment_under_several_agreements():
    j=Job("order",1,0.,"H100",1,1.,0.,3.,5.,10.,1.,5.,0.,0.,True)
    s=SimpleNamespace(jobs=(j,), actual={j.id:.5}, T=6, cap=np.ones(4,int),
        beta=np.array([.0006,.01,.0006,.0006]), idle=np.full(4,.01), gpu_type="H100",
        demand=np.full(6,8000.),rrp=np.full(6,60.),meta={"seed":101})
    a=build(s)
    summary,c,jobs,grid=a.run()
    row=jobs.iloc[0]
    assert all(r["commit"] for r in a.platform.records) and len(a.platform.records)==3
    assert len(a.platform.histories)==1 and row.outsourced and c.wins.sum()==1
    assert row.success and row.service==row.locked_price
    assert c.sold.sum()==c.bought.sum()==row.service
    assert grid["busy"].sum()==.5
