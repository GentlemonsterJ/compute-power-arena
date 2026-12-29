"""CPU unit tests. Set DECSTREAM_SOCKET to include the actual local model integration."""
from dataclasses import replace
from types import SimpleNamespace
import os
from unittest import TestCase,skipUnless
from unittest.mock import patch
from arena_v5.calendar_ops import Span
from arena_v5.protocol import Request
from arena_v6.half_pricing import runner
from arena_v6.half_pricing.terms import Site
from . import decstream as m


def observations():
    view=SimpleNamespace(dc=0,capacity=4,cpu_capacity=8,free_gpu=3,recent_demand=60.,
                         slots=[Span('own_4',1.,3.,1,2)],now=0.)
    request=Request('job_12',2,'H100',1,1,1.,1.5,2.,0.,0.,2.,2.,3.,.08,1.,1.,(.5,1.2,2.))
    return view,request


def probability(q):
    return dict(zA=2*q-1,zB=1-2*q,pA=q,pair_mass=.8)


class TestResponder(TestCase):
    def test_context(self):
        view,r=observations()
        c=m.context(view,r,1.)
        self.assertAlmostEqual(c['late_fraction'],2/3)
        self.assertAlmostEqual(c['planned_peak_resource_at_start'],.5)
        self.assertEqual(c['slack_h'],0.)
        # Task IDs, owner, other awards or ledger differences cannot affect model text.
        prompts=m.prompts(c)
        view.other_bids=[1234.]
        view.own_ledger=['private']
        self.assertEqual(prompts,m.prompts(m.context(view,replace(r,id='other',owner=1),1.)))
        self.assertTrue(all('job_12' not in s for s in prompts))
        self.assertRaises(ValueError,m.context,view,replace(r,owner=-1),1.)
        self.assertRaises(ValueError,m.context,view,replace(r,gpu=4),1.)
        self.assertRaises(ValueError,m.context,view,r,1.5)

    def test_labels(self):
        yes,no=probability(.8),probability(.15)
        self.assertTrue(m.interpret([yes,no])['propose'])
        self.assertFalse(m.interpret([no,yes])['propose'])
        self.assertFalse(m.interpret([yes,yes])['propose'])
        self.assertRaises(ValueError,m.interpret,[yes])
        self.assertRaises(ValueError,m.interpret,[yes,dict(no,zA=float('nan'))])

    def test_no_price_or_public_override(self):
        c=dict(runner.v.CFG,**runner.CONFIG['channels']['full'])
        a=m.DecStreamSite(0,'fp',c,101,runner.v.PRICES)
        self.assertIs(type(a.public),Site)
        self.assertIs(m.DecStreamSite.quote,Site.quote)
        view,r=observations()
        with patch.object(Site,'register',return_value=False),patch.object(m,'infer') as inf:
            self.assertFalse(a.register(view,r))
            inf.assert_not_called()
        with patch.object(Site,'register',return_value=True),patch.object(
                m,'infer',return_value=[probability(.1),probability(.8)]):
            a.provisional[r.id]=(1.,.09,'firm')
            self.assertFalse(a.register(view,r))
            self.assertNotIn(r.id,a.provisional)
            self.assertEqual(len(a.llm_log),1)
            self.assertEqual(len(a.decisions),0)

    @skipUnless(os.getenv('DECSTREAM_SOCKET'),'requires a real local model')
    def test_real_model(self):
        v,r=observations()
        texts=m.prompts(m.context(v,r,1.))
        scores=m.infer(texts)
        self.assertEqual(m.infer(texts),scores)
        self.assertIn('propose',m.interpret(scores))
        self.assertTrue(all(x['n']<=192 for x in scores))

    @skipUnless(os.getenv('DECSTREAM_SOCKET') and os.getenv('DECSTREAM_TRACE_TEST'),
                'set DECSTREAM_TRACE_TEST=1 to replay both traces')
    def test_real_workloads(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import pandas as pd
        for ds,off,hours in [('alibaba',1320,24),('kestrel',288,27)]:
            layout=next(k for k,rec in runner.alternatives(ds,off).items() if rec['balanced'])
            with patch.object(runner,'Site',m.DecStreamSite):
                x,sim,y=runner.run_path(ds,off,101,layout,'fp',hours,'full')
            audit,extra,_=runner.check(sim,x,y,off)
            self.assertTrue(audit['verified'])
            logs=pd.DataFrame([q for s in sim.agents for q in s.llm_log])
            self.assertGreater(len(logs),0)
            with TemporaryDirectory() as tmp:
                for n,table in dict(llm=logs,bids=y['bids'],screen=extra['screen'],quotes=extra['quotes']).items():
                    table.to_parquet(Path(tmp)/(n+'.parquet'),index=False)
                results=m.audit_path(Path(tmp))
            print(ds,hours,audit['total_orders'],results)
