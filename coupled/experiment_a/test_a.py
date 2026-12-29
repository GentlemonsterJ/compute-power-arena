import unittest, json
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pandas as pd
from .run import price_fit, evidence, Locked, CFG, TRACE
from .analyze import referee
from arena_v82.prices import Prices
from arena_v82.agent import Bidder

ROOT=Path(__file__).parent
class PricingTests(unittest.TestCase):
    def test_masked_histories(self):
        req=SimpleNamespace(rules=SimpleNamespace(termination=1.25),hours=2.)
        events=[dict(now=i,registered=[0,1],price=.3,winner=i%2,termination=1.25,hours=2.) for i in range(20)]
        saved=json.dumps(events)
        changed=[dict(e,price=1.4) if e['winner']==1 else e for e in events]
        def pred(m,ev):
            return price_fit(m,Prices(10),'C',ev,0,21,req,[0,1],.5)[0]
        for m in ('prior','own'):
            np.testing.assert_array_equal(pred(m,events),pred(m,changed))
        self.assertGreater(np.abs(pred('model',events)-pred('model',changed)).max(),.1)
        self.assertGreater(np.abs(pred('own',events)-pred('prior',events)).max(),.01)
        self.assertEqual(json.dumps(events),saved)
        self.assertEqual(len(evidence(events,0,'own')),len(events))
    def test_no_prior_difference_on_first_order(self):
        req=SimpleNamespace(hours=1.)
        for m in ('own','prior','model'):
            p,f,s,n,b=price_fit(m,Prices(10),'C',[],0,0,req,[0,1,2,3],.5)
            self.assertEqual((n,b),(0,0))
            np.testing.assert_array_equal(p,f)
            np.testing.assert_array_equal(s,f)
    def test_referee(self):
        one=np.ones(6)
        p,v=referee(np.array([.3,.3,.3,.3,.3,.3]),one,np.array([.3,.4,.4,.4,.2,.3]),
             np.array([np.inf,.4,.3,.3,np.inf,.2]),np.array([0,1,1,2,0,1]),one,.1*one)
        np.testing.assert_allclose(p,[1,1,.5,1/3,0,0])
        np.testing.assert_allclose(v,.2*p)
    def test_smoke_first_divergence(self):
        # The first action difference must be reproduced by the pre-decision shadow.
        seen=set()
        for p in (ROOT/'runs/smoke').glob('*/*/mixed'):
            def steps(arm):
                q=pd.read_parquet(p/f'F_{arm}_dc1'/'quotes.parquet')
                return q[q.public&q.dc.eq(0)].reset_index(drop=True)
            a=steps('model')
            for alt in ('own','prior','flat30','park'):
                b=steps(alt)
                for i in range(min(len(a),len(b))):
                    x,y=a.iloc[i],b.iloc[i]
                    for col in ['job_id','forecast_cost','retention','start','roster','hours']:
                        self.assertEqual(x[col],y[col])
                    self.assertEqual(x['shadow_'+alt],y.unit_price)
                    if x.unit_price!=y.unit_price:
                        seen.add(alt)
                        break
        self.assertEqual(seen,{'own','prior','flat30','park'})
        self.assertEqual(TRACE,json.loads((ROOT/'smoke_pass.json').read_text())['trace'])
if __name__=='__main__':unittest.main()
