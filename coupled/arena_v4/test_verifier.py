"""Tamper checks for the independent audit. No production policy involved."""
import unittest
import numpy as np
import pandas as pd

from arena_v4.verify import verify, POLICY
from arena_v4.supply import Supply
from execute import hardware


class TestAudit(unittest.TestCase):
    def setUp(self):
        self.hw = hardware('kestrel', 111)
        self.cpu = np.full(4, 160)
        self.offset = 288
        # Warm and local tasks, two simultaneous finishes on one return link,
        # expiration while running, and a missed job that never started.
        self.j = j = pd.DataFrame(dict(
            job_id=list('abcdef'), arrival=[-.25,0,0,.1,.1,.4],
            start=[-.2,.25,.25,.1,.25,np.nan], end=[.05,.5,.5,.2,.75,np.nan],
            owner=[1,0,0,2,2,3], executor=[1,1,1,2,2,3],
            gpu_count=[1,2,1,1,1,1], actual=[.25,.25,.25,.1,1,.25],
            due=[0,.55,.55,.5,.5,.75], hard=[.25,.85,.85,.75,.75,.95],
            status=['late','on_time','late','on_time','terminated','terminated'],
            settled=[.05,.54,.58,.2,.75,.95], fine=[.05,0,.03,0,2.,2.],
            unit_price=[0,.2,.1,0,0,0], payment=[0,.4,.1,0,0,0],
            auction=[0,.01,.01,.01,0,0],
            target=[None,.25,.25,None,None,None], asked=[False,True,True,True,False,False],
        ))
        j['cpu'] = 12
        j['transferable'] = True
        j['est'] = j['reserve'] = .2
        j['contract'] = 1.
        j['delay_penalty_rate'] = 1.
        j['termination_penalty'] = 2.
        j['customer'] = 3.
        j['input_data_size'] = j['output_data_size'] = 0.
        j.loc[j.owner!=j.executor, 'output_data_size'] = (
            (.04*3600 - POLICY['rtt_s'][1]/2)*POLICY['network_mbps'][1]/8000)
        j['transfer'] = j.output_data_size*POLICY['transfer_per_gb'][1]
        self.source = j[['job_id','arrival','owner','actual','contract','customer']].copy()
        meter = Supply(self.hw,self.offset)
        busy = [[0,.2,0,0],[0,.05,.1,0],[0,.75,.25,0],[0,0,.25,0],[0,0,0,0]]
        electricity = np.zeros(4)
        for q,b in enumerate(busy, start=-1):
            result = meter.settle(q, b)
            if q>=0:
                electricity += result['bill']
        self.grid = pd.DataFrame(meter.rows)
        self.centers = c = pd.DataFrame(dict(
            dc=range(4),revenue=[6,0,6,3],fines=[.03,0,2,2],
            transfer=[j.transfer.sum(),0,0,0],auction=[.02,0,.01,0],
            bought=[.5,0,0,0],sold=[0,.5,0,0],electricity=electricity))
        c['profit'] = c.revenue+c.sold-c.bought-c.fines-c.transfer-c.auction-c.electricity

    def check(self):
        return verify(self.j, self.grid, self.centers, self.hw, self.cpu,
                      hours=1, offset=self.offset, source=self.source)

    def test_cohort_and_causality(self):
        result = self.check()
        self.assertEqual(result['verified_jobs'],5)
        self.assertEqual(result['verified_trades'],2)
        self.assertLess(result['max_price_error'],1e-8)
        self.assertLess(result['max_profit_error'],1e-8)
        self.j = self.j.iloc[:-1].copy()
        with self.assertRaisesRegex(ValueError,'source cardinality'):
            self.check()

    def test_tampered_log(self):
        for table,row,col,bad in [
                (self.j,1,'job_id','a'), (self.j,2,'payment',.5),
                (self.j,2,'settled',.54), (self.j,1,'status','late'),
                (self.j,4,'fine',3.),(self.j,5,'auction',.02),
                (self.j,2,'cpu',155),(self.j,2,'gpu_count',40),
                (self.j,2,'actual',.3),(self.j,3,'end',.8),
                (self.grid,0,'q',-2),(self.grid,2,'busy_h1',.25),
                (self.grid,0,'price3',123.),(self.grid,3,'bill1',100.),
                (self.grid,2,'shared_mw',1.),(self.grid,2,'base_price',200.),
                (self.centers,3,'revenue',0.),(self.centers,2,'electricity',0.),
                (self.centers,2,'profit',1.),(self.centers,0,'bought',0.)]:
            with self.subTest(row=row,col=col):
                old = table.at[row,col]
                try:
                    table.at[row,col] = bad
                    with self.assertRaises(ValueError):
                        self.check()
                finally:
                    table.at[row,col] = old
        self.check()


if __name__ == '__main__':
    unittest.main()
