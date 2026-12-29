"""Post-auction diagnostics tested without an environment or an agent."""
import unittest
import pandas as pd
import numpy as np

from .diagnostics import calc, draw, grid, market, measures


def sample(prices, budget, chosen, hours=1.):
    uid='28406'
    bids=[]; quotes=[]
    for dc in range(4):
        offer=prices[dc] if dc<len(prices) else None
        bids.append(dict(job_id=uid,bidder=dc,status='valid' if offer is not None else 'pass',
                         unit_price=offer,start=9.,won=dc==chosen,all_in=offer*hours if offer is not None else None))
        if offer is not None:
            quotes.append(dict(job_id=uid,dc=dc,unit_price=offer,start=9.,hours=hours,
                          forecast_cost=.05,retention=1.,expected_margin=offer*hours-.05,win_p=.7))
    sold=chosen>=0
    j=dict(job_id=uid,owner=chosen,executor=chosen,contract=hours,gpu_count=1,budget=budget,start=9.,
           unit_price=prices[chosen] if sold else None,customer=prices[chosen]*hours if sold else 0.,fine=0.)
    a=dict(job_id=uid,registered=len(prices),valid=len(prices),executor=chosen,hours=hours,time=8.,
           best_cost=min(prices)*hours if prices else None,
           decision='awarded' if sold else 'over_budget' if prices else 'no_registration')
    return (pd.DataFrame([j]),pd.DataFrame([a]),pd.DataFrame(bids),
            pd.DataFrame(quotes,columns='job_id dc unit_price start hours forecast_cost retention expected_margin win_p'.split()))


class Diagnostics(unittest.TestCase):
    def test_auction_615_and_tick_tradeoff(self):
        tables=sample([.2]*4,1,1)
        self.assertEqual(draw(103,'28406',np.arange(4)),1)
        for tick in [.1,.05,.02,.01]:
            o,b=market(*tables,103,tick)
            self.assertTrue(o.all_equal.iat[0])
            np.testing.assert_allclose(b.draw_p,.25)
            np.testing.assert_allclose(b.ev,.15/4)
            np.testing.assert_allclose(b.best_price,.2-tick)
            np.testing.assert_allclose(b.gain,.2-tick-.05-.15/4)
            self.assertEqual(measures(o,b,0)['four_equal_pct'],100)
        # Same minimum, wrong lottery draw.
        with self.assertRaisesRegex(ValueError,'lottery'):
            market(*sample([.2]*4,1,2),103,.1)

    def test_budget_single_pass_and_no_offer(self):
        for prices,budget,chosen in [([],.2,-1),([.5],.4,-1),([.5],.5,0)]:
            o,b=market(*sample(prices,budget,chosen),103,.1)
            m=measures(o,b,0)
            self.assertEqual(o.winning_price.isna().iat[0],chosen<0)
            self.assertTrue(np.isnan(m['tie_multi_pct']))
            if prices:
                self.assertAlmostEqual(b.best_price.iat[0],budget)
                self.assertEqual(b.draw_p.iat[0],float(chosen>=0))
                self.assertAlmostEqual(b.best_ev.iat[0],budget-.05)
            else:
                self.assertEqual(m['bid_n'],0)
                self.assertTrue(np.isnan(m['gain01_pct']))
        j,o,b,q=sample([.1],.1,0)
        q['forecast_cost']=.5;q['expected_margin']=-.4
        _,d=market(j,o,b,q,103,.1)
        self.assertEqual(d.pass_best.iat[0],1)
        self.assertAlmostEqual(d.gain.iat[0],.4)
        self.assertEqual(d.price_gain01.iat[0],0.)

    def test_pressure_and_repricing(self):
        j,a,b,q=sample([.2,.3],.9,0)
        _,t=market(j,a,b,q.assign(avoided_bill=.04),103,.1)
        self.assertAlmostEqual(t.adj_ev.iat[0],.19)
        self.assertAlmostEqual(t.adj_ev.iat[1],0.)
        self.assertAlmostEqual(t.solo_ev.iat[0],.85)
        self.assertAlmostEqual(t.pressure.iat[0],.7)
        self.assertAlmostEqual(t.pressure.iat[1],.775)
        j,a,b,q=sample([.2],.9,0)
        _,t=market(j,a,b,q,103,.1)
        self.assertAlmostEqual(t.pressure.iat[0],0.)

    def test_missing_probability_and_cost(self):
        j,o,b,q=sample([.2,.3],1,0)
        a,z=market(j,o,b,q.drop(columns=['win_p','forecast_cost']),103,.1)
        m=measures(a,z,2)
        self.assertEqual(m['bid_n'],1)
        self.assertTrue(np.isnan(m['brier']) and np.isnan(m['ev']))
        self.assertTrue(np.isnan(m['multi_improve01_pct']))
        self.assertEqual(m['multi_pct'],100.)
        with self.assertRaisesRegex(ValueError,'off grid'):
            market(*sample([.14],1,0),103,.1)
        with self.assertRaisesRegex(ValueError,'first-price'):
            market(j.assign(customer=.3),o,b,q,103,.1)

    def test_against_exhaustive_counterfactual(self):
        rng=np.random.default_rng(34)
        for tick in [.1,.05,.02,.01]:
            prices=grid(tick)
            n=36
            hours=rng.choice([.25,1.,1.5,16.75],n)
            own=rng.integers(len(prices),size=n)
            opponent=[rng.choice(prices,size=i%4) for i in range(n)]
            other=np.array([min(row,default=np.inf)*h for row,h in zip(opponent,hours)])
            n_other=np.array([sum(row==min(row)) if len(row) else 0 for row in opponent])
            cost=rng.uniform(-.1,1.6,n)
            budget=rng.choice(prices,n)*hours
            retention=rng.uniform(.25,1,n)
            out=calc(hours,budget,prices[own],own,np.round(other,9),n_other,cost,retention,prices)
            for i in range(n):
                def score(p):
                    gross=round(p*hours[i],9)
                    rivals=[round(r*hours[i],9) for r in opponent[i]]
                    if gross>round(budget[i],9) or any(r<gross for r in rivals):return 0.
                    return (hours[i]*retention[i]*p-cost[i])/(1+rivals.count(gross))
                scores=list(map(score,prices))
                self.assertAlmostEqual(out['best_ev'][i],max(0,max(scores)))
                self.assertAlmostEqual(out['ev'][i],scores[own[i]])
                self.assertAlmostEqual(out['gain'][i],max(0,max(scores))-scores[own[i]])
                self.assertAlmostEqual(out['alt_ev'][i],max(scores[:own[i]]+scores[own[i]+1:]))

if __name__=='__main__':unittest.main()
