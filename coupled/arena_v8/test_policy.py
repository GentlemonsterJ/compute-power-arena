import unittest
from types import SimpleNamespace as NS
import numpy as np
from .demand import ACCEPT, PRICES, chance, prior, choose, estimate, posterior, residual

class PriceDecision(unittest.TestCase):
    def setUp(self):
        self.r=NS(hours=1.,rules=NS(termination=.5))
        self.event=dict(now=3.,price=.4,winner=1,registered=(0,1),hours=1.,termination=.5)

    def test_one_binding_rival(self):
        pmf=np.zeros(len(PRICES)); pmf[3]=1.
        p=chance(pmf,1)
        self.assertTrue(np.allclose(p[:5],[1,1,1,.5,0]))
        self.assertTrue(np.allclose(chance(None,0),ACCEPT))
        self.assertAlmostEqual(prior(3).sum(),1.)
        self.assertAlmostEqual(prior(3)[0],1-(14/15)**3)

    def test_time_changes_best_response(self):
        p=np.zeros(len(PRICES)); p[4]=.7;p[6]=.4
        def decision(cost):
            k,t,values,_,_=choose([0.,1.],np.array([1.,.75]),np.array(cost),1.,p)
            return PRICES[k],t,values[k]
        k,t,v=decision([.10,.15])
        self.assertEqual((k,t),(.5,0))
        self.assertAlmostEqual(v,.28)
        k,t,v=decision([.64,.20])
        self.assertEqual((k,t),(.7,1))
        self.assertAlmostEqual(v,.13)

    def test_history_order_and_cutoff(self):
        a=[dict(self.event,price=.2)]*15+[dict(self.event,price=.7)]*15
        def p(e,m):
            return estimate(e,0,4.,self.r,[0,1],m,.5)[0]
        np.testing.assert_allclose(p(a,'mean64'),p(a[::-1],'mean64'))
        self.assertGreater(p(a,'sequence')[4],p(a[::-1],'sequence')[4])
        np.testing.assert_allclose(p(a,'prior'),p([],'sequence'))
        with self.assertRaises(ValueError):p([dict(self.event,now=5.)],'adaptive')

    def test_own_win_is_a_bound(self):
        pmf=prior(1)*4
        pmf[3:]+=.5*prior(1)[3:]/prior(1)[3:].sum()
        w=estimate([dict(self.event,winner=0)],0,3.,self.r,[0,1],'adaptive',.5)[0]
        np.testing.assert_allclose(w,chance(pmf/pmf.sum(),1))

    def test_two_clocks(self):
        self.assertAlmostEqual(posterior(.7,.12,.42,True),.4)
        self.assertAlmostEqual(posterior(.7,.12,.42,False),.7*.88/.79)
        self.assertEqual(residual([dict(won=False)]),(0.,0))
        self.assertEqual(residual([dict(won=True,energy=5,cost=2,hours=6)]),(.1,1))

if __name__=='__main__':unittest.main()
