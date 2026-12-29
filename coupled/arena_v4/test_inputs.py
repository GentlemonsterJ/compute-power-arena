"""Input boundary and pairing tests. Use --quality to export the descriptive data checks."""
from functools import lru_cache
import json
import sys
import unittest

import numpy as np
import pandas as pd

from arena_v4 import inputs as d


@lru_cache(None)
def sample(ds, off, seed, variant):
    return d.load(ds, off, seed, variant)


def capacity_evidence(ds, off):
    src = d._source(ds)
    row = d._window(ds, off)
    cal = src[src.t.between(row.calibration_begin * 3600, row.calibration_end * 3600, inclusive='left')
              & src.y.between(300, 86400)]
    completed = d._kestrel_end().loc[cal.index] if ds == 'kestrel' else cal.t + cal.y
    cutoff = 3600 * (off - d.CONF['warm'])
    published = completed + d.PRED['report_delay_s'] < cutoff
    h = cal.y.sum() / 3600
    strict_h = cal.loc[published, 'y'].sum() / 3600
    return dict(dataset=ds, offset=off, calibration_jobs=len(cal), calibration_h=h,
                last_completion_h=completed.max()/3600, warm_start_h=cutoff/3600,
                delayed_reports=int((~published).sum()), reported_h=strict_h, frozen_gpu=int(row.gpu_total),
                strict_gpu=int(max(4, np.ceil(strict_h/168/d.CONF['target']))))


class InputTests(unittest.TestCase):
    def test_legacy_hardware_and_history(self):
        for ds, off in d.WINDOWS.index:
            row = d._window(ds, off)
            a = d.hardware(ds, off)
            raw = json.loads((d.B / "runs" / f"{ds}_{off}/101/NDANE/done.json").read_text())
            b = tuple(np.asarray(raw[key]) for key in ("idle", "beta", "cap"))
            self.assertEqual(sum(b[2]), row.gpu_total)
            for left, right in zip(a,b):
                np.testing.assert_array_equal(left, right)
            np.testing.assert_array_equal(d.cpu_capacity(a[2]), np.maximum(a[2]*16,128))
            view = capacity_evidence(ds,off)
            self.assertLess(view['last_completion_h'], view['warm_start_h'])
            self.assertAlmostEqual(view['calibration_h'], row.calibration_h)
            self.assertEqual(int(np.ceil(view['calibration_h']/168/.75)), view['frozen_gpu'])
            for cutoff in (off-24,off):
                h = d._history(ds,cutoff)
                self.assertLess(h.reported.max(), cutoff*3600)
                self.assertTrue(h.y.between(300,86400).all())
                self.assertLessEqual(len(h), d.PRED['history_size'])
                if ds == 'kestrel':
                    end = d._kestrel_end().loc[h.index]
                    self.assertTrue((end + d.PRED['report_delay_s'] == h.reported).all())

    def test_exact_cohorts(self):
        for ds,off in d.WINDOWS.index:
            for seed in d.CONF['seeds']:
                x = sample(ds,off,seed,'frozen')
                old = pd.read_parquet(d.B / 'inputs' / f'{ds}_{off}_{seed}.parquet')
                pd.testing.assert_frame_equal(x[old.columns], old, check_exact=True)
                self.assertTrue(x.job_id.astype(int).is_unique)
                self.assertTrue(x.gpu_count.eq(1).all() and x.gpu_type.eq(d.GPU[ds]).all())
                self.assertTrue(x.cpu.between(1,d.cpu_capacity(d.hardware(ds,off)[2]).min()).all())
                self.assertEqual(x.cpu.dtype.kind,'i')
                self.assertEqual(x.attrs['truth_column'],'actual')
                self.assertTrue(x.arrival.is_monotonic_increasing)
                fields = ['arrival','job_id','cpu','gpu_type','gpu_count','tier','actual']
                y = sample(ds,off,seed,'causal')
                pd.testing.assert_frame_equal(x[fields], y[fields], check_exact=True)
                self.assertTrue(y.contract.between(.25,24).all())
                self.assertTrue(y.reserve.between(y.est,24).all())
                self.assertTrue((y.hard < d.CONF['hours']+d.CONF['tail']).all())
                self.assertTrue((y.termination_penalty+1e-8 >= (y.hard-y.due)*y.delay_penalty_rate).all())
                s = y[y.arrival >= 0]
                self.assertFalse(set(s.job_id) & set(d._history(ds,off).index))

    def test_variant_independence(self):
        exo = ['owner','transferable','input_data_size','output_data_size']
        for ds,off in d.WINDOWS.index:
            f, clock, keys, both = [sample(ds,off,101,v) for v in d.VARIANTS]
            for a,b in [(f,clock),(keys,both)]:
                pd.testing.assert_frame_equal(a[exo], b[exo], check_exact=True)
            for a,b in [(f,keys),(clock,both)]:
                pd.testing.assert_frame_equal(a.drop(columns=exo), b.drop(columns=exo),check_exact=True)
            vals = d._assign(ds,101,list(f.job_id[::-1])+['999999999'])
            for field, val in zip(exo,vals):
                np.testing.assert_array_equal(both[field].to_numpy(),val[-2::-1])
            self.assertFalse(np.array_equal(f.owner,both.owner))

    def test_estimates_independent_of_hidden_labels_and_future_rows(self):
        for ds,off in d.WINDOWS.index:
            src = d._source(ds)
            features = src[['cpu', 'grp', 'req']]
            h = d._history(ds,off)
            y = sample(ds,off,101,'causal').query('arrival>=0').head(10).copy()
            result = y[['est','reserve','contract']].to_numpy()
            y['actual'] = 99999
            mixed = pd.concat([sample(ds,off,101,'causal').iloc[:1],y])
            d._rebuild(ds,off,mixed)
            np.testing.assert_array_equal(result,mixed[['est','reserve','contract']].iloc[1:].to_numpy())
            q = y[['job_id','arrival']]
            np.testing.assert_array_equal(result,d._predict(ds,off,q,features,h))
            np.testing.assert_array_equal(result[:3],d._predict(ds,off,q.iloc[:3],features,h))
            with self.assertRaises(ValueError):
                d._predict(ds,off,y,features,h)
            with self.assertRaises(ValueError):
                d._predict(ds,off,q,src,h)
            bad = h.copy()
            bad.loc[h.index[-1],'reported'] = 3600*(off+q.arrival.min())
            with self.assertRaises(ValueError):
                d._predict(ds,off,q,features,bad)

    def test_clock_effect(self):
        # A controlled prior with exactly 64 nearby reports in each time band.
        ds = 'alibaba'
        h = pd.DataFrame({'reported':np.arange(128)+1,'t':[0]*64+[43200]*64,
                          'grp':1,'req':np.inf,'cpu':8,'y':[3600]*64+[14400]*64},
                         index=[str(i) for i in range(128)])
        q = pd.DataFrame({'job_id':['998','999'],'arrival':[0,12]})
        src = pd.DataFrame({'grp':1,'req':np.inf,'cpu':8},index=q.job_id)
        x = d._predict(ds,1320,q,src,h)
        np.testing.assert_array_equal(x[:,0],[1,4])
        np.testing.assert_array_equal(x[:,2],[1,4])

    def test_invalid_keys(self):
        for a in [('alibaba',288,101),('alibaba',1320,1),('kestrel',288,102,'hidden')]:
            with self.assertRaises(ValueError):
                d.load(*a)


def export():
    rows = []
    history = []
    capacities = []
    dst = d.HERE / 'input_checks'
    dst.mkdir(exist_ok=True)
    for ds,off in d.WINDOWS.index:
        capacities.append(capacity_evidence(ds,off))
        cap = d.hardware(ds,off)[2]
        cpus = d.cpu_capacity(cap)
        for cutoff in (off-24,off):
            h = d._history(ds,cutoff)
            history.append(dict(dataset=ds,offset=off,cutoff_h=cutoff,
                                reports=len(h),last_report_h=h.reported.max()/3600,
                                cpu_max=h.cpu.max(),median_h=h.y.median()/3600))
        for seed in d.CONF['seeds']:
            base = sample(ds,off,seed,'frozen').query('arrival>=0')
            for variant in d.VARIANTS:
                q = sample(ds,off,seed,variant).query('arrival>=0')
                actual, errors = q.actual.sum(), q.est-q.actual
                rows.append(dict(dataset=ds,offset=off,variant=variant,seed=seed,n=len(q),
                    gpu=int(cap.sum()),cpu_max=int(q.cpu.max()),
                    above_min_cpu=int((q.cpu>min(cpus)).sum()),
                    above_own_cpu=int((q.cpu>cpus[q.owner]).sum()),
                    pressure_pct=100*actual/(cap.sum()*d.CONF['hours']),
                    actual_h=actual,estimate_h=q.est.sum(),estimate_pct=100*q.est.sum()/actual,
                    mae_h=errors.abs().mean(),rmse_h=(errors.pow(2).mean())**.5,
                    reserve_cover_pct=100*(q.reserve>=q.actual).mean(),
                    billed_h=q.contract.sum(),gross_aud=q.customer.sum(),
                    over24=int((q.contract>24).sum()),hard_max_h=q.hard.max(),
                    no_wait_upper_pct=100*q.loc[q.arrival+q.actual<=q.due,'actual'].sum()/actual,
                    no_wait_failure_pct=100*(q.arrival+q.actual>q.hard).mean(),
                    owner_change_pct=100*(base.owner!=q.owner).mean(),
                    mobility_change_pct=100*(base.transferable!=q.transferable).mean(),
                    total_gb=(q.input_data_size+q.output_data_size).sum()))
    frame = pd.DataFrame(rows)
    frame.to_csv(dst/'by_seed.csv',index=False)
    mean = frame.drop(columns='seed').groupby(['dataset','offset','variant'],sort=False).mean()
    mean.to_csv(dst/'means.csv')
    pd.DataFrame(history).to_csv(dst/'reports.csv',index=False)
    pd.DataFrame(capacities).to_csv(dst/'capacity.csv',index=False)
    print(mean.round(3).to_string())


if __name__ == '__main__':
    run_export = '--quality' in sys.argv
    if run_export:
        sys.argv.remove('--quality')
    result = unittest.main(verbosity=2,exit=False)
    if not result.result.wasSuccessful():
        raise SystemExit(1)
    if run_export:
        export()
