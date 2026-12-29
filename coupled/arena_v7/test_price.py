from dataclasses import replace
import unittest,json
from unittest.mock import patch
from .pricing import Pricing,GRID
from .test_ops import offer_site,call
class TestPrice(unittest.TestCase):
    def setUp(self):
        self.a,_,self.v,self.j=offer_site()
        self.r=call(self.a,self.v,self.j)
    def price(self,k,r):
        p=Pricing(self.a,k,'kestrel',288,101)
        self.assertTrue(p.register(self.v,r))
        q=p.quote(self.v,r,(0,2))
        self.assertIn(q.unit,GRID)
        self.assertEqual(q.start,p.assessments[-1]['start'])
        self.assertEqual(q.unit,p.decisions[-1]['unit_price'])
        return p
    def test_same_public_state_and_sealed_bid(self):
        with patch('arena_v7.pricing.choose',return_value={'index':9}) as mock:
            sellers=[self.price(k,self.r) for k in ('fp','park','ewa','dron','mahrl','nfsp','llm')]
            state=json.loads(sellers[0].decisions[0]['observation'])
            self.assertEqual(set(state),{'dc','roster','obs','slot'})
            self.assertEqual((len(state['obs']),len(state['slot'])),(30,6))
            self.assertEqual(state['roster'],[0,2])
            for s in sellers:self.assertEqual(state,json.loads(s.decisions[0]['observation']))
            mock.assert_called_once_with('public_price',state,list(GRID))
            self.assertEqual(sellers[-1].decisions[-1]['unit_price'],1.)
    def test_park_quantization(self):
        p=Pricing(self.a,'park','kestrel',288,101)
        for raw,unit in [(.012,.1),(.30,.30),(.35,.4),(1.41,1.4),(1.88,1.5)]:
            state=dict(dc=0,roster=[0],obs=[1.,0.,1.]+[0.]*27,slot=[0,0,raw-.25,1,0,0])
            self.assertEqual(GRID[p.decide(state,0.)[0]],unit)
    def test_no_customer_budget_or_actual(self):
        m=replace(self.j,customer=2*self.j.customer,late_rate=2*self.j.late_rate,termination=2*self.j.termination)
        r=call(self.a,self.v,m)
        for k in ('fp','park','ewa'):
            a,b=self.price(k,self.r),self.price(k,r)
            self.assertEqual(a.decisions,b.decisions)
    def test_feedback_delayed_and_once(self):
        p=self.price('ewa',self.r)
        self.assertEqual(p.learning.N,0.)
        p.receive(self.r.id,1.1,1.25,True,1.,.2,.1)
        self.assertAlmostEqual(p.feedback[0]['reward'],.7)
        self.assertEqual(p.learning.N,1.)
        with self.assertRaises(KeyError):p.receive(self.r.id,1.1,1.25,True,1.,.2,.1)
    def test_no_policy_fallback(self):
        with patch('arena_v7.pricing.choose',return_value={'index':15}):
            with self.assertRaises(ValueError):self.price('llm',self.r)

class EmptyMarket(unittest.TestCase):
    def test_empty_trace_is_not_a_missing_order(self):
        import pandas as pd
        from .experiment import complete_empty_schema
        extra=dict(quotes=pd.DataFrame(),feedback=pd.DataFrame())
        complete_empty_schema(extra,pd.DataFrame({'status':['pass']}))
        self.assertEqual(len(extra['quotes']),0)
        self.assertEqual(len(extra['feedback']),0)
        self.assertEqual(extra['feedback'].energy_cost.sum(),0.)
        with self.assertRaises(AssertionError):
            complete_empty_schema(extra,pd.DataFrame({'status':['valid']}))
