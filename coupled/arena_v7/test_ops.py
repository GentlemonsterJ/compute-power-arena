"""Run from reproduce/ with source coupled/arena_v7/env.sh; "$PY" -m unittest arena_v7.test_ops"""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from arena_v5.protocol import Task, View, Terms, Notice
from arena_v5.market import invite
from arena_v6.half_pricing.terms import CONFIG, Site, Rules, CustomerRequest
from arena_v6 import run as v
from arena_v7.operations import Operations, attach


def offer_site(kind='rule'):
    config = dict(v.CFG, **CONFIG['channels']['full'],
                  **{k:v.CONFIG[k] for k in ('block_h','keep_fraction','batch_limit','batch_min_gain')})
    site = Site(0,'fp',deepcopy(config),101,deepcopy(v.PRICES))
    site.rights=site.public.rights=frozenset(v.CONFIG['stages']['full'])
    controller = Operations(kind,101)
    attach(site,controller)
    view = View(0,20,'H100',0.,0,2,64,.001,.0005,2,64,(),(),
                tuple([120.]*4+[20.]*92),(),(),(),0.,(),())
    j=Task('test',0,0.,'H100',1,4,1.,1.,1.,3.,5.,2.,.1,.5,'standard',True,1.,1.,(1.,1.))
    return site,controller,view,j


def call(site,vw,j):
    r = invite(j,0,vw.now,vw.now,j.due,site.c)
    return CustomerRequest(j.id,-1,j.model,j.gpu,j.cpu,j.est,j.reserve,j.hours,vw.now,0.,
                           j.due,j.due,j.hard,0.,0.,0.,r.samples,rules=Rules.from_budget(j))


class TestOperations(unittest.TestCase):
    def test_pass_and_legal_times(self):
        a,o,w,j=offer_site('llm')
        with patch('arena_v7.llm_client.choose',return_value={'index':0}) as pick:
            a.propose_plan(w,{})
            r=call(a,w,j)
            self.assertFalse(a.public.register(w,r))
            stage,obs,actions=pick.call_args.args
            self.assertEqual(stage,'public_entry')
            self.assertEqual(actions[0]['action'],'pass')
            self.assertGreaterEqual(len(actions),3)
            self.assertTrue(all(0<=x['wait_h']<=2 for x in actions[1:]))
            self.assertFalse(set(obs)&{'real','actual','customer','budget','roster','job_id'})
            self.assertFalse(a.public.provisional)
            self.assertFalse(a.public.risk_pending)
            pick.return_value={'index':1}
            r=replace(r,id='test2')
            self.assertTrue(a.public.register(w,r))
            self.assertEqual(a.public.candidate_start(r),actions[1]['wait_h'])
            self.assertEqual(a.public.risk_pending[r.id]['start'],actions[1]['wait_h'])
            pick.return_value={'index':123}
            with self.assertRaisesRegex(ValueError,'outside legal'):
                a.dispatch(w,j)

    def test_sale_rights_cannot_be_reoffered(self):
        a,o,w,j=offer_site('llm')
        # A one-card site can sell 4 GPU-hours per four-hour block.
        # A signed sale must not be hidden from a second channel or the next plan.
        w=replace(w,capacity=1,free_gpu=1)
        with patch('arena_v7.llm_client.choose',return_value={'index':0}) as pick:
            a.propose_plan(w,{0:3.})
            r=call(a,w,j)
            pick.return_value={'index':1}
            self.assertTrue(a.public.register(w,r))
            offer = a.public.quote(w,r,(0,))
            a.public.notice(Notice(r.id,0.,-1,(0,),0,offer.unit,offer.start),offer)
            count=pick.call_count
            remote=invite(replace(j,id='new',owner=1),0,0.,0.,j.due,a.c)
            self.assertFalse(a.register(w,remote))
            self.assertEqual(pick.call_count,count)
            self.assertEqual(o.records[-1]['source'],'forced')
            self.assertEqual(o.records[-1]['action'],'pass')

    def test_decision_rights(self):
        a,o,w,j=offer_site('llm')
        with patch('arena_v7.llm_client.choose',return_value={'index':1}) as pick:
            d=a.dispatch(w,j)
            self.assertTrue(d.ask)
            self.assertEqual(d.start,1.)
            self.assertFalse(a.dispatch(w,replace(j,mobile=False)).ask)
            best=Terms(j.id,3,.01,1.,2.,1.,0.,0.)
            self.assertTrue(a.accept(w,j,d,(best,),best))
            pick.return_value={'index':0}
            self.assertFalse(a.accept(w,replace(j,id='other'),d,(best,),best))
            self.assertNotIn('other',a.pending_eta)

    def test_return_checkpoint_and_frozen_inference(self):
        _,_,w,j=offer_site()
        actions = [dict(action='pass'),dict(action='bid',cost=1.)]
        x=Operations('rl',101,train=True)
        x.begin(0)
        x.decide('public_entry',w,j,actions,1)
        self.assertFalse(x.weights)
        x.decide('public_entry',replace(w,now=2.,own_ledger=(('revenue',8.),)),j,actions,1)
        self.assertFalse(x.weights)
        info = x.finish(5.)
        self.assertEqual(info['updates'],1)
        self.assertEqual([r['reward'] for r in x.records],[8.,-3.])
        self.assertEqual([r['return_aud'] for r in x.records],[5.,-3.])
        with self.assertRaises(ValueError):
            x.finish(5.)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'state.json'
            x.save(path)
            y=Operations('rl',101).load(path)
            with self.assertRaises(ValueError):
                y.begin(1)
            y.begin(0)
            y.decide('public_entry',w,j,actions,1)
            y.finish(-999.)
            np.testing.assert_array_equal(x.weights['public_entry'],y.weights['public_entry'])
            self.assertEqual(y.episodes,1)
            self.assertNotIn('reward',json.loads(y.records[0]['observation']))

    def test_paired_trace_and_replay(self):
        from arena_v7.experiment import plans,play,alternatives,layout_in_worker
        for p in plans('smoke').itertuples():
            ds,off,seed=p.dataset,p.offset_h,p.seed
            x=v.inputs(ds,off,seed,12)
            with layout_in_worker(ds,off,alternatives(ds,off)[p.layout]) as (hw,cpu):
                def run(ops):
                    paths,audit,_=play(ds,off,seed,['fp']*4,x,12,hw,cpu,ops)
                    self.assertTrue(audit['verified'])
                    if ops:
                        rewards=paths['operations'].groupby('dc').reward.sum()
                        np.testing.assert_allclose(rewards,paths['centers'].set_index('dc').profit,atol=1e-8)
                    return paths
                a=run(None)
                b=run([Operations('rule',seed) for i in range(4)])
                for k in ('jobs','centers','orders','bids','schedule','ledger','flow','grid',
                          'quotes','feedback','actions','sales'):
                    pd.testing.assert_frame_equal(a[k],b[k],check_exact=True)
                ops=[Operations('rl',seed,train=True) for i in range(4)]
                c=run(ops)
                self.assertTrue(all(o.episodes==1 and o.weights for o in ops))
                self.assertTrue(any(np.linalg.norm(z)>0 for o in ops for z in o.weights.values()))
                self.assertTrue(c['operations']['index'].lt(c['operations']['n_options']).all())
                self.assertFalse(c['operations'].observation.str.contains('actual|frozen_owner|budget').any())
                d=run([Operations('rl',seed,train=True) for i in range(4)])
                pd.testing.assert_frame_equal(c['operations'],d['operations'],check_exact=True)


if __name__=='__main__':
    unittest.main()
