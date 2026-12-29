"""Run from coupled with python -m unittest arena_v6.paper_adaptations.test_opponent."""
import tempfile
from pathlib import Path
from unittest import TestCase

import numpy as np
import torch

from .opponent import Opponent, Settings, double_target

OBS = np.linspace(0.1, 0.9, 16, dtype=np.float32)
MASK = np.array([True, False, True])


def toy(agent, n=160):
    rows = []
    for _ in range(n):
        choice, aux = agent.choose(OBS, MASK, True)
        rows.append((OBS, MASK, choice, aux, 1.5 if choice == 2 else -1.5,
                     None, None, True))
    return rows


class PricingTest(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_double_and_terminals(self):
        x = torch.zeros(2, 2)
        online = lambda _: torch.tensor([[1., 10., 2.], [2., 3., 4.]])
        target = lambda _: torch.tensor([[9., 12., 3.], [3., 9., 2.]])
        y = double_target(online, target, x, torch.tensor([[1, 0, 1], [0, 0, 0]], dtype=bool),
                          torch.tensor([1., -1.]), torch.tensor([False, True]), .5)
        torch.testing.assert_close(y, torch.tensor([2.5, -1.]))

    def test_price_masks_and_no_bad_actions(self):
        for kind in ('dron','nfsp'):
            a = Opponent(kind,16,3,0)
            for train in (True, False):
                for _ in range(100):
                    self.assertEqual(a.choose(OBS, [False, True, False], train)[0], 1)
            with self.assertRaises(ValueError):
                a.choose(OBS, [False]*3, False)
            with self.assertRaises(ValueError):
                a.learn([(OBS, MASK, 1, {'br':True}, 0., None, None, True)])

    def test_dron_peer_representation_and_learning(self):
        a = Opponent('dron',16,3,3)
        with torch.no_grad():
            self.assertFalse(torch.allclose(a.q(torch.tensor(OBS)), a.q(torch.tensor(OBS)*torch.tensor([1.]*4+[0.]*12))))
        old = a.q.peers[0].weight.detach().clone()
        for _ in range(5):
            info = a.learn(toy(a))
        self.assertFalse(torch.equal(old,a.q.peers[0].weight))
        self.assertEqual(a.choose(OBS,MASK,False)[0],2)
        self.assertEqual(info['transitions'],800)
        self.assertEqual(info['reservoir'],0)
        self.assertEqual(info['steps'],100)

    def test_nfsp_distinct_buffers_and_imitation(self):
        a = Opponent('nfsp',16,3,6,Settings(replay=100,reservoir=50))
        # Only the BR arm recommends 2. Imitating the average branch would instead favor 0.
        batch = [(OBS,MASK,(2 if i%4==0 else 0),{'br':i%4==0},0.,None,None,True)
                 for i in range(400)]
        for _ in range(2):
            info = a.learn(batch)
        self.assertEqual((info['replay'],info['reservoir'],info['br_observations']),(100,50,200))
        self.assertTrue(all(row[2]==2 for row in a.sl))
        self.assertGreater(sum(a.choose(OBS,MASK,False)[0]==2 for _ in range(100)),95)

    def test_seeds_isolation_save_restore(self):
        state = torch.random.get_rng_state().clone()
        with tempfile.TemporaryDirectory() as tmp:
            for kind in ('dron', 'nfsp'):
                a, b = [Opponent(kind,16,3,11) for _ in range(2)]
                for _ in range(5):
                    a.choose(OBS, MASK, False)
                t1,t2 = toy(a),toy(b)
                self.assertEqual([t[2:4] for t in t1], [t[2:4] for t in t2])
                self.assertEqual(a.learn(t1),b.learn(t2))
                path = Path(tmp)/'model.pt'
                b.save(path)
                c = Opponent(kind,16,3,11).load(path)
                self.assertEqual([c.choose(OBS,MASK,False) for _ in range(24)],
                                 [b.choose(OBS,MASK,False) for _ in range(24)])
                self.assertEqual(len(c.rl),0)
        self.assertTrue(torch.equal(torch.random.get_rng_state(),state))
