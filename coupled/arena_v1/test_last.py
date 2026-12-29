from test_calendar import fixture,order,Agent,deepcopy
from planning import RULES


def test_right_censored_seller_receives_observed_energy_bill():
    a=fixture([order()],{"J":12.})
    k=Agent(0,"ewa","fixed",deepcopy(a.c),41)
    a.players[0]=k
    _,_,j,h=a.run()
    assert j.iloc[0].status=="terminated" and j.iloc[0].service==0
    assert j.iloc[0].worked_h==5.75
    assert k.N==1 and not k.chosen and not a.ewa_pending
    assert k.A.min()<0


def test_flat_tariff_keeps_constrained_dispatch():
    from power import Power
    import numpy as np
    g=Power("flat")
    m=np.ones((2,4))*.05
    d=np.array([7500.,13000.])
    r=np.array([-100.,400.])
    z=g.clear(m,d,r)
    assert np.all(z["price"]==RULES["flat_aud_per_mwh"])
    assert np.all(g.prices(m,d,r)==z["price"])
    assert np.allclose(z["gen"].sum(1),z["load"].sum(1))


def test_no_inquiry_without_local_reservation():
    a=fixture([order(gpu=8)],{"J":1.},cap=1,real_agents=True)
    s,_,jobs,_=a.run()
    assert not s["asked"] and s["auction"]==0 and jobs.iloc[0].status=="terminated"
