"""Validation by direct load differences and Grid.clear, never simulator traces."""
import unittest
from types import SimpleNamespace

import numpy as np

from .power import PowerModel, DT


def own(now=0., cards=6, demand=5.5):
    slots = () if not cards else (SimpleNamespace(jid='local', start=0., end=4., gpu=cards),)
    return SimpleNamespace(dc=0, quarter=int(now*4), now=now, work=(), slots=slots,
                           prices=tuple(np.arange(96) * 0.3 - 5.), recent_demand=demand*24)


def award(start=0., est=.25, winner=2):
    return dict(winner=winner, start=start, est=est, gpu=1, now=0., hard=40.)


class PowerTests(unittest.TestCase):
    def setUp(self):
        self.model = PowerModel([.003]*4, [.0005]*4, [10]*4)
        for q in range(-96, 0):
            base = 60. if q == -1 else 80.
            self.model.publish(q, base, [base+5, base+7, base+11, base+5])

    def test_joint_reversal_and_grid_dispatch(self):
        m, v = self.model, own()
        starts = [0., .25]
        plan = m.predict(v, [award()], starts, .25)
        naive = m.predict(v, [award()], starts, .25, mode='no_commit')
        self.assertEqual(np.argmin(naive['cost']), 0)
        self.assertEqual(np.argmin(plan['cost']), 1)
        self.assertGreater(plan['cost'][0], plan['direct'][0])
        self.assertAlmostEqual(plan['cost'][1], plan['direct'][1])
        after = m.chosen(v, plan, 0., .25)
        self.assertGreater(after[0, 1], plan['prices'][0, 1])
        for addition, price in [(0, plan['prices']), (.0005, after)]:
            mw = plan['mw'].copy()
            mw[0, 0] += addition
            self.assertTrue(np.allclose(price, m.grid.clear(mw, np.full(96, 10000.), plan['base'])['price']))
        self.assertAlmostEqual(plan['cost'][0],
            ((plan['mw'][0,0]+.0005)*after[0,0]-plan['mw'][0,0]*plan['prices'][0,0])*DT)
        np.testing.assert_array_equal(plan['rival'][:,0], 0.)
        self.assertAlmostEqual(plan['rival'][0,2], .0005)
        self.assertAlmostEqual(naive['rival'].sum(), 0.)
        self.assertGreater(naive['mw'][0,2], m.idle[2])
        self.assertAlmostEqual(plan['base'][0], 60.)  # no historical premium counted twice
        screen = m.predict(v, [award(0., .25, winner=0)], starts, .25)
        np.testing.assert_allclose(screen['mw'],naive['mw'])

    def test_partial_slots_and_next_day(self):
        m, v = self.model, own(.07)
        starts = np.array([.07,.124,.25,.4,.73,3.375,8.,23.99,24.,24.06])
        for est in (.01, .125, .25, 1., 11.311, 24.):
            a = m.predict(v, [award(1.5, .6)], starts, est)
            b = m.predict(v, [], starts, est, mode='historical')
            np.testing.assert_allclose(a['hist_cost'],b['cost'])
            # Brute-force every meter through the end without repeating jobs.
            n = int(np.ceil((starts.max()+est)*4))
            before = np.vstack([a['mw'], np.tile(a['mw'][-1],(n-96,1))])
            base = np.resize(a['base'], n)
            prices = m.grid.prices(before, None, base)
            ticks = np.arange(n)*DT
            for k, s in enumerate(starts):
                task = np.maximum(0.,np.minimum(ticks+DT,s+est)-np.maximum(s,ticks))*.0005/DT
                after = before.copy()
                after[:,0] += task
                new = m.grid.prices(after, None, base)
                self.assertAlmostEqual(a['cost'][k], DT*(new[:,0]@after[:,0]-prices[:,0]@before[:,0]))
                self.assertAlmostEqual(a['direct'][k], DT*(new[:,0]@task))
                self.assertAlmostEqual(b['cost'][k], DT*(np.resize(v.prices,n)@task))
                np.testing.assert_allclose(new[:96],m.chosen(v,a,s,est))

    def test_all_stations_against_independent_interval_sums(self):
        rng = np.random.default_rng(731)
        m = self.model
        for _ in range(35):
            v = own(rng.uniform(.001,.24), cards=int(rng.integers(9)),
                    demand=rng.random()*11.)
            i = v.dc = int(rng.integers(4))
            starts = rng.uniform(v.now,24.,size=25)
            est = rng.uniform(.0001,35.)
            a = m.predict(v, [award(9.,10.,(i+2)%4)], starts, est, gpu=2)
            n = int(max(96,np.ceil((starts.max()+est)*4)))
            before = np.vstack((a['mw'], np.tile(a['mw'][-1],(n-96,1))))
            b = np.resize(a['base'],n)
            p = m.grid.prices(before,None,b)
            ticks = np.arange(n)*DT
            for k, start in enumerate(starts):
                d = np.maximum(0.,np.minimum(ticks+DT,start+est)-np.maximum(ticks,start))
                after = before.copy()
                after[:,i] += .001*d/DT
                q = m.grid.prices(after,None,b)
                expected = DT*(q[:,i]@after[:,i]-p[:,i]@before[:,i])
                self.assertAlmostEqual(expected,a['cost'][k],places=10)

    def test_information_and_calendar(self):
        m, v = self.model, own()
        baseline = m.predict(v, [award()], [0.], .1)
        with self.assertRaises(ValueError):
            m.predict(v, [dict(award(), now=.1)], [0.], .1)
        with self.assertRaises(ValueError):
            m.publish(-1, 0., [0.]*4)
        with self.assertRaises(ValueError):
            m.predict(own(cards=10), [], [0.], .25)
        self.assertEqual(m.predict(v, [], [], .125)['cost'].shape,(0,))
        # Out-of-contract extra fields cannot enter the prediction.
        result=m.predict(v,[dict(award(),actual=1e6,queue=99,budget=999.)],[0.],.1)
        for key in baseline:
            np.testing.assert_array_equal(baseline[key],result[key])
        self.assertEqual(len(m.history), 96)
        self.assertEqual(v.slots[0].gpu, 6)
        m.publish(0, 30., [31.]*4)
        with self.assertRaises(ValueError):
            m.predict(v, [], [0.], .25)

    def test_cold_and_full_slots(self):
        m=PowerModel([.003]*4,[.0005]*4,[10]*4,{'cold_base':-10.})
        v=own(cards=10,demand=0.)
        z=m.predict(v, [], [4.], .5)
        self.assertAlmostEqual(z['cost'][0], -.0025)
        self.assertAlmostEqual(z['direct'][0], -.0025)
        # A handoff partway through a quarter must not duplicate GPU power.
        v.slots[0].end = .125
        z=m.predict(v, [], [.125], .125, gpu=10)
        self.assertAlmostEqual(z['mw'][0,0], .003+.0005*5)
        self.assertAlmostEqual(z['cost'][0], ((.008*170.)-(.0055*-10.))*.25)


if __name__=='__main__':
    unittest.main()
