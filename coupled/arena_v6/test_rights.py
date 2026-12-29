from types import SimpleNamespace as Obj
import pytest
from arena_v5.calendar_ops import Calendar,Span
from .rights import Account,Plan,Limit,split,Screen

def req():
    return Obj(id='job',est=6.,reserve=8.,hard=20.,gpu=1,cpu=1)

def test_exact_block_limits_and_atomic_commit():
    a=Account(2,4)
    c=Calendar(2,8)
    a.publish(1,Plan(0,(Limit(0,1.),Limit(0,4.),Limit(0,1.))))
    assert list(split(0,4,4))==[(0,0,4)]
    assert not any(a.evaluate(c,req(),3.)[:2])
    assert a.sold=={}
    a.commit(c,req(),3.)
    assert a.sold=={0:1.,1:4.,2:1.}
    a.publish(2,Plan(0,(Limit(0,1.),)))
    assert a.evaluate(c,req(),3.)[1]
    with pytest.raises(ValueError):a.commit(c,req(),3.)
    assert a.sold=={0:1.,1:4.,2:1.}
    a.publish(3,Plan(0,(Limit(0,8.),)))
    with pytest.raises(ValueError):a.commit(c,req(),3.)

def test_late_hold_not_billed_as_work_and_home_can_consume_buffer():
    a=Account(2,4)
    c=Calendar(2,8,[Span('local',10.,11.,1,2)])
    a.publish(0,Plan(0,(Limit(0,8),Limit(0,8),Limit(1,8))))
    keep,quota,_=a.evaluate(c,req(),3.)
    assert keep and not quota and c.fits(3.,11.,1,1)
    with pytest.raises(ValueError): a.commit(c,req(),3.)
    assert not a.sold

def test_bad_plan_cannot_replace_good_one():
    a=Account(3,4)
    p=Plan(0,(Limit(2,8.),))
    a.publish(0,p)
    for bad in [Plan(1,(Limit(2,8.),)),Plan(0,(Limit(4,8.),)),Plan(0,(Limit(0,float('nan')),))]:
        with pytest.raises(ValueError):a.publish(1,bad)
        assert a.plan==p

def test_bidding_another_time_cannot_bypass_guard():
    a=Account(2,4)
    a.publish(0,Plan(0,(Limit(0,8),Limit(0,8),Limit(2,0))))
    fake=Obj(register=lambda v,r:True,candidate_start=lambda r:0,quote=lambda v,r,n:Obj(start=4))
    gate=Screen(fake,a,Calendar(2,8),[])
    v=Obj(dc=0,now=0)
    assert gate.register(v,req())
    with pytest.raises(ValueError):gate.quote(v,req(),(0,))
    assert not a.sold
