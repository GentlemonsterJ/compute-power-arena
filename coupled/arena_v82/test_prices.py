import unittest
from itertools import product
from types import SimpleNamespace as NS
import numpy as np
from .prices import Prices,estimate,pmf,tail,chance,optimize
from arena_v8.demand import prior
from .agent import other_bill
from arena_v8.power import PowerModel

class MarketTests(unittest.TestCase):
    def test_anchor(self):
        for tick in (1,2,5,10):
            s=Prices(tick)
            self.assertEqual(len(s.grid),140//tick+1)
            for i in (1,2,3):
                np.testing.assert_allclose(s.base[i,s.anchor],prior(i))
                np.testing.assert_allclose(s.mass.sum(),1)
            self.assertTrue((s.accept>0).all())
            self.assertAlmostEqual(s.grid[0],.1);self.assertAlmostEqual(s.grid[-1],1.5)
    def test_tie(self):
        for n in range(1,4):
            m=np.tile([0.,1.,0.],(n,1))
            np.testing.assert_allclose(chance(m,True),[1.,1/(1+n),0])
            np.testing.assert_allclose(chance(m,False),[1.,.5,0])
    def test_enumerated(self):
        d=np.array([[.1,.7,.2],[.4,.1,.5],[.05,.85,.1]])
        y=[]
        for k in range(3):
            y.append(sum(np.prod([d[i,c] for i,c in enumerate(z)])/(1+z.count(k)) for z in product(range(k,3),repeat=3)))
        np.testing.assert_allclose(chance(d,True),y)
    def test_censor(self):
        s=Prices(1);base=s.mass;zero=base*0
        np.testing.assert_allclose(pmf(zero,zero,base),base)
        c=zero.copy();c[s.index(.4)]=5
        p=pmf(zero,c,base)
        self.assertLess(p[0],base[0]); self.assertAlmostEqual(p.sum(),1.)
        self.assertAlmostEqual(p[30],p[40])
        self.assertGreater(pmf(c,zero,base)[30],p[30])
    def test_visible(self):
        s=Prices(1); r=NS(hours=3,rules=NS(termination=1.))
        event=dict(now=1,registered=(0,1,2,3),winner=1,price=.19,termination=1.,hours=3)
        for stage in 'ABC':
            with self.assertRaises(ValueError):estimate(s,stage,[event],0,.9,r,[0,1,2],.5)
            p,*_=estimate(s,stage,[event],0,1,r,[0,1,2],.5)
            self.assertTrue((np.diff(p)<1e-9).all())
            self.assertTrue((p>=0).all())
    def test_min(self):
        p=Prices(1)
        d=np.zeros((3,len(p.grid)));d[:,10]=1
        i,t,*_=optimize(p.grid,np.array([1.,1.]),np.array([.3,.2]),10,chance(d,True))
        self.assertEqual((p.grid[i],t),(.19,1))
    def test_power(self):
        m=PowerModel(np.full(4,.002),np.full(4,.0004),np.full(4,10))
        v=NS(dc=0,quarter=0)
        r=NS(est=2.,gpu=1,due=4.,earliest=0)
        x=np.tile((m.grid.shared-.0001)/4,(96,4))
        f=dict(mw=x.copy(),base=np.ones(96)*80,prices=80+m.grid._shadow(x)[1])
        self.assertEqual(other_bill(m,f,[],v,r,[0])[0],0.)
        self.assertGreater(other_bill(m,f,[],v,r,[0,1])[0],0.)
        np.testing.assert_array_equal(f['mw'],x)
if __name__=='__main__':unittest.main()
