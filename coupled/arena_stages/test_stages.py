from environment import *
from scenarios import scenario
import pytest
def config(**opts):
 return dict(pred='est',terms='full',**opts)
def test_info():
 a=scenario(config(),'alibaba',2160,101)
 b=scenario({'pred':'est','freeze':True},'alibaba',2160,101)
 assert all(q.reserve>=q.est>0 and q.termination>=q.penalty_rate*(q.hard-q.due)-1e-7 for q in a.jobs if q.arrival>=24)
 assert [j.id for j in a.jobs]==[j.id for j in b.jobs]
 ar=Arena(a)
 assert not hasattr(ar.view(0),'actual')
 j=next(q for q in a.jobs if q.arrival>=a.w)
 assert not hasattr(broadcast(j),'revenue') and broadcast(j).hours==j.contract*j.gpu
def test_termination():
 for mode in [True,False]:
    s=scenario(config(terminate=mode),'kestrel',288,101)
    j=replace(next(q for q in s.jobs if q.arrival>s.w),mobile=False,est=1,reserve=1)
    s.jobs=(j,);s.actual[j.id]=s.T
    ar=Arena(s); _,_,f,_=ar.run(); q=f.iloc[0]
    assert q.fine==j.termination and q.service==0 and not q.success
    assert np.isclose(q.worked_h,(j.hard if mode else s.T)-q.start)
def test_noslot():
    s=scenario(config(open=True),'kestrel',288,101)
    ar=Arena(s,rules=s.rules)
    ar.activate()
    j=next(j for j in s.jobs if j.arrival>=s.w)
    j=replace(j,mobile=True,termination=200,hard=j.arrival+40)
    ar.now=j.arrival
    v=ar.view(j.owner)
    full=Slot("x",v.capacity,v.now,v.now+99,True,False,v.now)
    slot,ask,decision=ar.players[j.owner].outsource(replace(v,slots=(full,)),j)
    assert slot is None and ask and decision["fallback"]==200
def test_site_balance():
    import json
    from collections import Counter
    z=json.loads(open("V5/config.json").read())
    for d,t in [('kestrel',288),('alibaba',2160)]:
        samples={k:scenario(v,d,t,101) for k,v in z.items()}
        a=samples['V5_A'];e=samples['V5_E']
        assert Counter(j.owner for j in a.jobs)==Counter(j.owner for j in e.jobs)
        assert [getattr(j,'tier',None) for j in a.jobs]==[getattr(j,'tier',None) for j in e.jobs]
        assert all(s.cap.sum()==a.cap.sum() for s in samples.values())
        assert np.array_equal(samples['V5_Rotate1'].cap,np.roll(samples['V5_F'].cap,1))
