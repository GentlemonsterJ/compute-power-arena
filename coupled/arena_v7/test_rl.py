"""Run from coupled with python -m unittest arena_v7.test_rl."""
import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

from arena_v6.paper_adaptations.policy import GRID
from .rl import PricePolicy, checkpoint, project, ADAPTED
from .rl_train import PriceOnly, six, tick

OBS = six(np.linspace(-.25,1.1,30))
SLOT = six(np.array([0.125,.25,.0625,.9,.5,0]))


class TestPricing(unittest.TestCase):
    def test_prices(self):
        self.assertEqual([project(i/14) for i in range(15)], list(range(15)))
        self.assertEqual([project((i+.5)/14) for i in range(14)],list(range(1,15)))
        self.assertEqual(tick(torch.tensor([0.,1.])).tolist(),[0.,1.])
        for bad in (-.001, np.inf, np.nan):
            with self.assertRaises(ValueError):
                project(bad)

    def test_no_selection_and_inference_identity(self):
        raw = PricePolicy("mahrl_raw","kestrel",101,0,168)
        with patch.object(raw.net,"select",side_effect=AssertionError("forbidden selection")):
            idx, aux = raw.choose(OBS,SLOT)
        train = PriceOnly("kestrel",101,0)
        self.assertEqual(project(train.price(OBS.copy(),SLOT.copy()[None],0,False)),idx)
        self.assertEqual(aux["weights"],"v6_validation_best")
        self.assertEqual(aux["best_episode"],train.warm_episode)
        self.assertAlmostEqual(GRID[idx],aux["actor_price"],delta=.05000001)
        with self.assertRaises(ValueError):
            raw.choose([0.]*29,SLOT)
        with self.assertRaises(ValueError):
            raw.choose(OBS,np.full(6,np.nan))

    def test_adjust_lower_not_upper(self):
        net = PriceOnly("kestrel",101,1)
        before = [[p.clone() for p in m.parameters()] for m in net.models]
        rows = [dict(priced_obs=OBS,options=SLOT[None],continuous=i/14,reward=i*.2) for i in range(10)]
        stats = net.learn(rows)
        self.assertGreater(stats["updates"],0)
        changed = [any(not torch.equal(a,b) for a,b in zip(params,m.parameters()))
                   for params,m in zip(before,net.models)]
        self.assertEqual(changed,[False,True,False,True])

    def test_eval_repeatable_and_frozen(self):
        for kind in ["dron","nfsp"]:
            models = [PricePolicy(kind,"alibaba",102,3,1296) for _ in range(2)]
            a,b = [[model.choose(OBS,SLOT)[0] for _ in range(80)] for model in models]
            self.assertEqual(a,b)
            self.assertTrue(all(0<=x<15 for x in a))
            self.assertEqual(models[0].net.decisions,0)
            if kind=="dron":
                self.assertEqual(len(set(a)),1)

    def test_all_frozen_provenances(self):
        for kind in ["dron","nfsp","mahrl_raw"]:
            for ds in ("kestrel","alibaba"):
                for seed in range(101,106):
                    for dc in range(4):
                        self.assertGreater(checkpoint(kind,ds,seed,dc)[1],0)

    @unittest.skipUnless((ADAPTED/"kestrel/101/trained.json").exists(),"complete the adaptation run first")
    def test_v7_validation_selection(self):
        for ds in ("kestrel","alibaba"):
            for seed in range(101,106):
                directory = ADAPTED/ds/str(seed)
                import pandas as pd
                log = pd.read_csv(directory/"learning.csv")
                meta = json.loads((directory/"trained.json").read_text())
                self.assertEqual(set(log.window),{"train","validation"})
                val = log.query('window=="validation"').groupby("episode").public_margin.mean()
                self.assertEqual(list(val.index),[0,1,3,5])
                self.assertAlmostEqual(val.max(),meta["best_validation"])
                self.assertEqual(val.idxmax(),meta["best_episode"])
                self.assertLess(log.audit_error.max(),1e-7)
                for dc in range(4):
                    model = PricePolicy("mahrl",ds,seed,dc,168)
                    self.assertIn(model.choose(OBS,SLOT)[0],range(15))


if __name__=="__main__":
    unittest.main()
