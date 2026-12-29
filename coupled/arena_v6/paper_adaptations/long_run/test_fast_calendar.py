"""Run as python -m arena_v6.paper_adaptations.long_run.test_fast_calendar [kestrel|alibaba]."""
import sys
import time
from types import SimpleNamespace
import random
import pandas as pd
import numpy as np
from arena_v5.calendar_ops import Calendar, Span
from .fast_calendar import menu, original, _profile, install


def test_windows():
    rnd=random.Random(6191)
    for k in range(1500):
        def spans():
            return tuple(Span(i,i+float(rnd.uniform(0,.5)),i+float(rnd.uniform(.55,.95)),1,2)
                         for i in range(25) if rnd.random()<.6)
        now=rnd.choice([0.,.25,1.25,3.9])
        v=SimpleNamespace(now=now,model='a',slots=spans(),firm_guard=spans() if k%3 else None,
            work=[SimpleNamespace(booking='firm',start=None)] if k%7 else [],capacity=rnd.choice([1,2,4]),
            cpu_capacity=rnd.choice([2,3,8]),beta=.00043,quarter=int(now*4),
            prices=tuple(rnd.uniform(-20,100) for i in range(96)),recent_demand=rnd.uniform(0,100))
        job=SimpleNamespace(model='a',earliest=now+.015,cutoff=rnd.uniform(6,22),hard=24.,due=15.,
            est=rnd.uniform(.08,6),reserve=rnd.uniform(.05,1.5),return_h=.013,
            gpu=1,cpu=2,samples=(.1,.3,6.,8.),late_rate=.2,termination=2.)
        c=dict(forecast_h=24,price_candidate_minutes=15,opportunity_aud_per_hour=.6,
               risk_mode=rnd.choice(['risk','timing','off']),credit_cap=.5,credit_hours=4)
        args=(v,job,c,k%2==0,4 if k%11 else None,'firm' if k%4 else 'other')
        a,b=original(*args),menu(*args)
        assert a==b,(k,a,b)
        cal=Calendar(v.capacity,v.cpu_capacity,v.slots)
        expected=[g for g,_ in cal.profile(v.quarter/4,.25,96)]
        np.testing.assert_array_equal(_profile(cal,v.quarter/4,96),expected)
    print('PASS 1500 menu and profile comparisons',flush=True)


def compare(ds):
    import torch
    torch.set_num_threads(1)
    from .. import runner as r
    from . import history_ext
    hw,cpu=history_ext.training_hw(ds)
    x,h,off=history_ext.inputs(ds,101)
    arm='mahrl' if ds=='kestrel' else 'dron'
    def run():
        models=r.nets(arm,ds,101)
        t=time.monotonic()
        y,au,me,st=r.play(ds,off,101,arm,models,x,h,hw,cpu,'train')
        print(ds,time.monotonic()-t,flush=True)
        assert au['verified']
        return y,st
    # Discard first call to pay framework startup once, then use alternating order.
    run()
    restore=install()
    fast,st1=run()
    restore()
    ref,st2=run()
    assert set(fast)==set(ref)
    for k in ref:
        pd.testing.assert_frame_equal(ref[k],fast[k],check_exact=True)
    pd.testing.assert_frame_equal(pd.DataFrame(st1),pd.DataFrame(st2),check_exact=True)
    print(ds,'PASS',len(fast),'tables and learning statistics',flush=True)


if __name__=='__main__':
    if len(sys.argv)==1:test_windows()
    else:compare(sys.argv[1])
