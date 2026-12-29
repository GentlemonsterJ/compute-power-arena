import math
import unittest
from types import SimpleNamespace as NS
import numpy as np
from scipy.integrate import quad
from scipy.stats import poisson
from .opportunity import opportunity


def view(cap=1, recent=24., spans=(), work=()):
    return NS(capacity=cap, now=1., recent_demand=recent,
              slots=tuple(NS(start=a, end=b, gpu=g) for a,b,g in spans), work=work)


def job(est=1.,gpu=1,hard=100.):
    return NS(est=est, gpu=gpu, hard=hard)


def local(rate=0.5, **changes):
    fields=dict(id=7, gpu=1, firm=False, local_contract=NS(late_rate=rate),
                start=None, booked=None, ready=1., est=1., hard=6.)
    fields.update(changes)
    return NS(**fields)


class OpportunityTests(unittest.TestCase):
    def test_hand_calculation(self):
        # One card, future offered load rises linearly from zero to one.
        got=opportunity(view(),job(),[1.,2.,9.],[0.,0.,0.])
        np.testing.assert_allclose(got, .02*np.array([1/math.e,1-1/math.e,1-1/math.e]))

    def test_no_double_fee_no_extra_bill(self):
        v=view(recent=0.)
        self.assertEqual(opportunity(v,job(),[1.],[13.])[0],0)
        v=view()
        a=opportunity(v,job(),[1.],[77.])[0]
        b=opportunity(v,job(),[1.],[0.])[0]
        self.assertEqual(a,b)

    def test_idle_queue_and_available_capacity(self):
        q=local(rate=.5,ready=1.375,hard=1.75)
        # Full displacement for the 0.375 h of standby. Prior rate is .02.
        a=opportunity(view(recent=0,work=(q,)),job(),[1.,2.],[0.,0.])
        np.testing.assert_allclose(a,[.375*(.5+.02)/2,0])
        b=opportunity(view(cap=2,recent=0,work=(q,)),job(),[1.],[0.])
        self.assertEqual(b[0],0)

    def test_bookings_only_once(self):
        booked=local(rate=.5,booked=1.5)
        v=view(cap=2,recent=0,work=(booked,),spans=[(1.5,2.5,1)])
        self.assertEqual(opportunity(v,job(),[1.],[0.])[0],0.)
        queued=local(id=8)
        v.work=(booked,queued)
        self.assertAlmostEqual(opportunity(v,job(),[1.],[0.])[0],.5*(.02+.5+.5)/3.)

    def test_off_grid_intervals_and_simultaneous_cards(self):
        v=view(cap=4,recent=53.5,spans=[(1.1,1.4,1),(2.3,3.0,2)])
        starts=np.array([2.62,1.,1.4,1.128,1.4])
        j=job(est=1.35,gpu=2,hard=3.05)
        actual=opportunity(v,j,starts,np.full(5,.7))
        def expected(t):
            free=v.capacity-sum(s.gpu for s in v.slots if s.start<=t<s.end)
            mu=v.recent_demand/24*min(t-1,1.)
            # Directly enumerate every possible number of future local cards.
            q=np.arange(70)
            delta=np.maximum(q+j.gpu-free,0)-np.maximum(q-free,0)
            return .02*(delta @ poisson.pmf(q,mu))
        for s,amount in zip(starts,actual):
            target=quad(expected,s,min(s+j.est,j.hard),points=[1.1,1.4,2.,2.3,3.])[0]
            self.assertAlmostEqual(target,amount,places=11)

    def test_hidden_data_and_mutation(self):
        v=view(cap=3,recent=35,spans=[(1.1,1.5,1)],work=(local(firm=True,rate=123),))
        req=job(); old=repr(v)
        a=opportunity(v,req,[1.2],[.5])
        self.assertEqual(repr(v),old)
        v.work[0].local_contract.late_rate=999.
        req.actual=123.
        v.future_price=1.e9
        np.testing.assert_array_equal(a,opportunity(v,req,[1.2],[.5]))
        self.assertEqual(opportunity(v,req,[],[]).size,0)
        with self.assertRaises(ValueError):opportunity(v,req,[1.],[])
        with self.assertRaises(ValueError):opportunity(v,req,[0.],[0.])
        with self.assertRaises(ValueError):opportunity(v,req,[1.],[0.],{'prior_cards':0})

if __name__=='__main__':unittest.main()
