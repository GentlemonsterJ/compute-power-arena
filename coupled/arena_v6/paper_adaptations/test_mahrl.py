from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase
import numpy as np
import torch
from .mahrl import Hierarchy, advantage, FEATURES, S
from .policy import DIM

class PolicyChecks(TestCase):
    def test_gae(self):
        a = advantage(torch.tensor([1.,3.]),torch.tensor([2.,1.]),.5,.8)
        torch.testing.assert_close(a,torch.tensor([.3,2.]))
    def test_sealed_candidates_and_learning(self):
        net=Hierarchy(DIM,100)
        rng=np.random.default_rng(44)
        x=rng.normal(size=DIM).astype('f')
        opts=rng.normal(size=(S,FEATURES)).astype('f')
        mask=np.array([True,False,False,True])
        k,_,p=net.select(x,opts,mask,False)
        self.assertEqual(p[1:3],[0.,0.])
        self.assertAlmostEqual(sum(p),1.,places=5)
        before=[[v.clone() for v in m.parameters()] for m in net.models]
        rows=[]
        for j in range(32):
            z=rng.normal(size=DIM).astype('f')
            k,lp,_=net.select(z,opts,mask,True)
            self.assertIn(k,(0,3))
            row=dict(obs=z,action=k,options=opts,mask=mask,logp=lp,reward=0.)
            if k==0:
                level=net.price(z,opts,k,True)
                self.assertTrue(0<=level<=1)
                row.update(continuous=level,priced_obs=z,reward=level+1.)
            rows.append(row)
        diag=net.learn(rows)
        self.assertGreater(diag['lower_n'],0)
        for m,b in zip(net.models,before):
            self.assertTrue(any(not torch.equal(old,new) for old,new in zip(b,m.parameters())))
        with TemporaryDirectory() as d:
            name=Path(d)/'weights.pt'
            net.save(name)
            clone=Hierarchy(DIM,200).load(name)
            self.assertEqual(net.select(x,opts,mask,False),clone.select(x,opts,mask,False))
            self.assertEqual(net.price(x,opts,0,False),clone.price(x,opts,0,False))
