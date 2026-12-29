"""E01 causal invariance and exact repeat checks on V8.2's real event loop.

The read-only interventions are those used by V8. Inputs are frozen before
any intervention. Run in an independent process, using the V7 Python shell.
"""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from arena_v4 import supply
from arena_v5 import verify as gridcheck
from arena_v8 import test_causality as interventions
from . import run

ROOT = Path(__file__).resolve().parent / 'causality'
HOURS, SEED, CUT = interventions.HOURS, interventions.SEED, interventions.CUT
PRICE_COUNT = 141
CLOCKS = {name:col for name,col in interventions.CLOCKS.items() if name != 'forecasts'}


def vector_hash(table):
    h = hashlib.sha256()
    for row in table[table.public].itertuples():
        h.update(row.price_prob)
        h.update(row.value_curve)
    return h.hexdigest()


def check_vectors(test, bids):
    test.assertGreater(len(bids), 0)
    # Stored vectors are rounded to eight decimals, not pickles or JSON.
    idx = bids.action.to_numpy(int)
    trial = (idx + 10) / 100.
    np.testing.assert_allclose(bids.unit_price, trial, atol=1.e-14, rtol=0.)
    np.testing.assert_allclose(bids.forecast_cost,
        bids.forecast_bill+bids.opportunity+bids.bias*bids.hours, atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(bids.est_value,
        bids.win_p*(bids.expected_margin+bids.avoided_bill), atol=1.e-12, rtol=0.)
    for col, expected in [('price_prob', bids.win_p), ('value_curve', bids.est_value)]:
        data = np.stack([np.frombuffer(b,dtype=np.float64) for b in bids[col]])
        test.assertEqual(data.shape, (len(bids),PRICE_COUNT))
        test.assertTrue(np.isfinite(data).all())
        np.testing.assert_allclose(data[np.arange(len(idx)),idx],expected,atol=5.1e-9,rtol=0.)
        if col == 'price_prob':
            test.assertTrue(((data>=0)&(data<=1)).all())
        else:
            np.testing.assert_allclose(data.max(axis=1),expected,atol=5.1e-9,rtol=0.)


def replay(test,row,data):
    snapshots=[]
    class Trace(run.Bidder):
        def register(self,view,req):
            # Only hash the existing public invitation and the local view. No
            # simulator handles, event outcomes or future inputs enter the agent.
            h=hashlib.sha256(repr((view,req,self.weight)).encode())
            entered=super().register(view,req)
            if self.fc is not None:
                for arr in (*self.options,self.opp,self.cost,self.fc['cost'],
                            self.fc['mw'],self.fc['rival'],self.fc['prices']):
                    a=np.ascontiguousarray(arr)
                    h.update(repr((a.shape,a.dtype.str)).encode())
                    h.update(a.tobytes())
            snapshots.append((view.now,self.dc,req.id,entered,h.hexdigest()))
            return entered

    with patch.object(run.e.v,'inputs',lambda *a: data.copy(deep=True)), \
            patch.object(run,'Bidder',Trace):
        y,checks,_=run.play(row,['model']*4,'E',1,HOURS)
    test.assertTrue(checks['verified'] and checks['audit8']['verified'])
    test.assertEqual(len(snapshots),len(y['announcements'])*4)
    test.assertEqual(len(snapshots),len(y['prebid']))
    test.assertFalse(y['feedback'].duplicated(['job_id','dc']).any())
    ledger=y['ledger']
    test.assertFalse(ledger[ledger.item!='electricity'].duplicated(['job_id','item']).any())
    test.assertFalse(ledger[ledger.item=='electricity'].duplicated(['dc','time']).any())
    q=y['quotes'].query('public')
    check_vectors(test,q)
    test.assertTrue((q.latest_meter==q.quarter-1).all())
    return y,checks['audit8'],snapshots


def compare(test,base,other,before=None):
    x,_,a=base
    y,audit,b=other
    if before is None:
        test.assertEqual(x.keys(),y.keys())
        keys=sorted(x)
    else:
        a,b=[[entry for entry in t if entry[0]<before] for t in (a,b)]
        keys=CLOCKS
    test.assertGreater(len(a),0)
    test.assertEqual(a,b)
    counts={}
    extras={}
    for key in keys:
        left,right=x[key],y[key]
        if before is not None:
            left,right=[df.loc[df[CLOCKS[key]]<before].reset_index(drop=True) for df in (left,right)]
            if not left.columns.equals(right.columns):
                # A future B2B order can append FP-only fields to a global
                # schema. Require each such field to be empty on the prefix.
                diff=left.columns.symmetric_difference(right.columns)
                for c in diff:
                    owner=left if c in left else right
                    test.assertTrue(owner[c].isna().all(),f'{key}.{c}')
                extras[key]=list(diff)
                cols=left.columns.union(right.columns)
                left,right=left.reindex(columns=cols),right.reindex(columns=cols)
        pd.testing.assert_frame_equal(left,right,check_exact=True,check_dtype=before is None,obj=key)
        counts[key]=len(left)
        if key=='quotes':
            test.assertEqual(vector_hash(left),vector_hash(right))
            curves=vector_hash(left)
            bids=int(left.public.sum())
    test.assertGreater(bids,0)
    return dict(exact=True,exclusive_cut_h=before,rows=counts,public_quotes=bids,
                prefix_views=len(a),inputs_and_forecasts_sha256=interventions.digest(a),
                both_vectors_sha256=curves,suffix_only_columns=extras,audit=audit)


class TestCausalE01(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ROOT.mkdir(exist_ok=True)
        cls.out=Path(tempfile.mkdtemp(prefix='E01_',dir=ROOT))
        print('Results:',cls.out,flush=True)

    def run_dataset(self,ds):
        row=next(row for row,a,_,_ in run.v8.jobs('smoke')
                 if a=='joint' and row['dataset']==ds and row['seed']==SEED)
        p=SimpleNamespace(**row)
        x=run.e.v.inputs(ds,p.offset_h,SEED,HOURS).copy(deep=True)
        report=dict(stage='E',cents=1,price_count=PRICE_COUNT,seed=SEED,
                    hours=HOURS,window=p.window,offset_h=p.offset_h,layout=p.layout,
                    source=run.hashes(),v8_source=run.v8.fingerprint(),
                    checks=run.e.digest(Path(__file__)),v8_interventions=run.e.digest(Path(interventions.__file__)))
        base=replay(self,row,x)
        y,audit,_=base
        report['audit']=audit
        report['repeat']=compare(self,base,replay(self,row,x))
        changed,n=interventions.changed_future(x)
        self.assertEqual(run.e.partition(x,SEED,p.offset_h),run.e.partition(changed,SEED,p.offset_h))
        later=replay(self,row,changed)
        self.assertFalse(y['orders'].time.equals(later[0]['orders'].time))
        report['future_orders']=dict(changed_arrivals=n,**compare(self,base,later,CUT))
        del later
        task=interventions.public_target(y)
        z=x.copy(deep=True)
        selected=z.job_id.astype(str)==str(task.job_id)
        self.assertEqual(int(selected.sum()),1)
        z.loc[selected,'actual']*=.5
        pd.testing.assert_frame_equal(z.drop(columns='actual'),x.drop(columns='actual'),check_exact=True)
        shorter=replay(self,row,z)
        j=shorter[0]['jobs'].set_index('job_id').loc[task.job_id]
        self.assertEqual(j.start,task.start)
        self.assertLess(j.end,task.end)
        self.assertGreater(j.end,task.arrival)
        self.assertAlmostEqual(j.end-task.start,task.actual*.5)
        report['hidden_runtime']=dict(job_id=str(task.job_id),arrival_h=task.arrival,start_h=task.start,
            end_h=task.end,changed_end_h=j.end,**compare(self,base,shorter,j.end))
        del shorter
        rates,external=interventions.electricity_paths(p)
        with patch.object(supply,'power_data',lambda: rates),patch.object(gridcheck,'_external',lambda: external):
            shock=replay(self,row,x)
        grid=shock[0]['grid']
        moved=grid.q.between(int(4*CUT),int(4*HOURS)-1)
        self.assertEqual(int(moved.sum()),48)
        np.testing.assert_allclose(grid.base_price-y['grid'].base_price,np.where(moved,60.,0.))
        report['future_grid']=dict(changed_quarters=int(moved.sum()),delta_aud_mwh=60.,
                                    **compare(self,base,shock,CUT+.25))
        self.assertEqual(report['source'],run.hashes())
        self.assertEqual(report['v8_source'],run.v8.fingerprint())
        run.e.write(self.out/(ds+'.json'),report)
        print(ds, {key:report[key]['public_quotes'] for key in
                   ('repeat','future_orders','hidden_runtime','future_grid')},flush=True)

    def test_kestrel(self):self.run_dataset('kestrel')
    def test_alibaba(self):self.run_dataset('alibaba')

if __name__=='__main__':unittest.main(verbosity=2)
