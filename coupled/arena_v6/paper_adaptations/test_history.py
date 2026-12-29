"""Run from coupled with python -m unittest arena_v6.paper_adaptations.test_history."""
import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pandas as pd

from arena_v6.half_pricing.runner import (v, Site, CONFIG, partition, CustomerReplay,
                                          check, metrics)
from . import history as h


class HistoricalInputs(unittest.TestCase):
    def test_exclusive_partitions_and_publication(self):
        ids = pd.read_csv(h.HERE/'partition_candidates.csv',dtype={'job_id':str})
        for ds in ('kestrel','alibaba'):
            meta = ids[ids.dataset==ds].set_index('job_id',verify_integrity=True)
            expiry = 0
            for split in ('train','validation'):
                p=h.PHASES[ds,split]
                reports,eligible=h._eligible(ds,split)
                self.assertTrue(meta.loc[eligible.index].partition.eq(split+'_candidate').all())
                self.assertTrue(eligible.reported.max()<p.label_end_h*3600)
                self.assertTrue(reports.reported.max()<p.prior_h*3600)
                self.assertGreaterEqual(p.meter_offset_h,expiry)
                expiry=p.meter_offset_h+p.hours+h.TAIL_H
                self.assertLessEqual(expiry,p.label_end_h)
                hw,cpu=h.hardware(ds,split)
                self.assertLessEqual(np.ptp(hw[2]),1)
                self.assertTrue((cpu>0).all())
                x,hours,off=h.inputs(ds,split,101)
                self.assertEqual(set(x.job_id),set(eligible.index))
                self.assertEqual(len(partition(x,101,off)),len(x)//2)
                self.assertLessEqual(np.ptp(np.bincount(x.owner)),1)
                self.assertTrue((x.hard<hours+h.TAIL_H).all())
                self.assertTrue((x.termination_penalty+1e-9>=x.delay_penalty_rate*(x.hard-x.due)).all())
            self.assertLessEqual(expiry,min(v.CFG['windows'][ds])-v.CFG['warm'])

    def test_hidden_durations_not_features(self):
        # Fix eligible cohort and publication flags, change every hidden runtime.
        for ds in ('kestrel','alibaba'):
            key=ds,'train'
            reports,eligible=h._eligible(*key)
            before,_,_=h.inputs(*key,101)
            hw0,_=h.hardware(*key)
            altered=eligible.copy()
            altered['y']=eligible.y.mod(3600)+300
            with patch.object(h,'_eligible',return_value=(reports,altered)):
                after,_,_=h.inputs(*key,101)
                hw1,_=h.hardware(*key)
            self.assertFalse(before.actual.equals(after.actual))
            pd.testing.assert_frame_equal(before.drop(columns='actual'),after.drop(columns='actual'),check_exact=True)
            for a,b in zip(hw0,hw1):
                np.testing.assert_array_equal(a,b)

    def test_full_fp_paths(self):
        for ds,split in h.PHASES:
            x,hours,off=h.inputs(ds,split,101)
            hw,cpu=h.hardware(ds,split)
            public=partition(x,101,off)
            cfg=dict(v.CFG,hours=hours,tail=h.TAIL_H,**CONFIG['channels']['full'],
                     **{k:v.CONFIG[k] for k in ('block_h','keep_fraction','batch_limit','batch_min_gain')})
            visible={k:w for k,w in cfg.items() if k not in {'arm','policies','policy','seeds','windows','allocation'}}
            agents=[Site(i,'fp',deepcopy(visible),101,deepcopy(v.PRICES)) for i in range(4)]
            for agent in agents:
                agent.rights=frozenset(v.CONFIG['stages']['full'])
            sim=CustomerReplay(x.copy(),hw,cpu,off,101,agents,cfg,cfg['signal'],public_ids=public)
            y=sim.run()
            audit,extra,meters=check(sim,x,y,off)
            row,_=metrics({**y,**extra},{},hours,audit,meters)
            self.assertTrue(audit['verified'])
            self.assertEqual(row['jobs'],len(x))
            self.assertGreater(row['public_bids'],0)
            self.assertLessEqual(y['grid'].closed_h.max()+off,h.PHASES[ds,split].label_end_h)
            print(ds,split,{k:row[k] for k in ['jobs','public_n','public_bids','public_multi','awarded']},
                  flush=True)


if __name__=='__main__':
    unittest.main()
