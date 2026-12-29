"""End-to-end causal checks on fresh V8 runs, isolated from the published output.

Run: source arena_v7/env.sh && "$PY" -m arena_v8.test_causality
D-cohort membership, public/private assignment, owners, hardware and seeds are
frozen ex ante. Interventions take place after input preparation, not during
construction of those experimental fixtures. No changes are made to raw files.
"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from arena_v4 import supply
from arena_v5 import verify as gridcheck
from . import run

ROOT = Path(__file__).resolve().parent / 'causality'
HOURS = 24
CUT = 12.
SEED = 101
# The grid timestamp is the meter close. All other times are availability times.
CLOCKS = {'quotes': 'time', 'prebid': 'time', 'orders': 'time', 'announcements': 'now',
          'forecasts': 'time', 'feedback': 'time', 'ledger': 'time', 'schedule': 'time',
          'sales': 'time', 'grid': 'closed_h'}


def digest(values):
    return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(',', ':'),
                                    default=lambda v: v.tolist()).encode()).hexdigest()


def verify(test, result):
    y, checks, _, examples = result
    test.assertTrue(checks['verified'] and checks['audit8']['verified'])
    test.assertFalse(y['feedback'].duplicated(['job_id', 'dc']).any())
    ledger = y['ledger']
    test.assertFalse(ledger[ledger.item != 'electricity'].duplicated(['job_id', 'item']).any())
    test.assertFalse(ledger[ledger.item == 'electricity'].duplicated(['dc', 'time']).any())
    test.assertEqual(len(examples), int(y['quotes'].public.sum()))
    # Only timestamps and hashes are retained for comparing complete observations.
    signatures = [(json.loads(v)['now'], hashlib.sha256(v.encode()).hexdigest()) for v in examples]
    return y, checks['audit8'], signatures


def compare(test, baseline, variant, before=None):
    left, _, a = baseline
    right, audit, b = variant
    tables, suffix_only = {}, {}
    if before is None:
        test.assertEqual(left.keys(), right.keys())
        keys = sorted(left)
    else:
        keys = CLOCKS
        a, b = [[r for r in rows if r[0] < before] for rows in (a, b)]
    test.assertTrue(a)
    test.assertEqual(a, b)
    for name in keys:
        def sub(t):
            if before is None:
                return t
            # Compare all records strictly before first possible observation.
            cutoff = t[CLOCKS[name]] < before
            return t[cutoff].reset_index(drop=True)
        u, v = sub(left[name]), sub(right[name])
        if before is not None and not u.columns.equals(v.columns):
            # A later first B2B bid can add FP diagnostics to the final table
            # schema. No non-null field in the observed prefix may be omitted.
            extras = u.columns.symmetric_difference(v.columns)
            for k in extras:
                owner = u if k in u else v
                test.assertTrue(owner[k].isna().all(), f'{name}.{k} differs in prefix')
            suffix_only[name] = list(extras)
            ordered = u.columns.union(v.columns)
            u, v = u.reindex(columns=ordered), v.reindex(columns=ordered)
        pd.testing.assert_frame_equal(u, v, check_exact=True, check_dtype=before is None, obj=name)
        tables[name] = len(u)
    test.assertEqual(tables['forecasts'], len(a))
    return dict(exclusive_cut_h=before, rows=tables, suffix_only_columns=suffix_only, public_quote_count=len(a),
                snapshot_sha256=digest(a), audit=audit, exact=True)


def changed_future(x):
    """Shift later orders and their visible terms without altering IDs or frozen roles."""
    z = x.copy(deep=True)
    after = z.arrival >= CUT
    shift = np.minimum(.5, (HOURS-z.loc[after, 'arrival']) / 2.)
    for key in ('arrival', 'due', 'hard'):
        z.loc[after, key] += shift
    # Preserve penalty fractions when changing nominal customer budgets.
    for key in ('customer', 'delay_penalty_rate', 'termination_penalty'):
        z.loc[after, key] *= .8
    pd.testing.assert_frame_equal(z.loc[~after], x.loc[~after], check_exact=True)
    if not (after.any() and (z.loc[after, 'arrival'] > x.loc[after, 'arrival']).all()):
        raise ValueError('missing intervention')
    return z, int(after.sum())


def public_target(y):
    """Offline selection of an exercised contract, never passed to an agent."""
    j = y['jobs']
    eligible = j[j.public & (j.arrival >= 4.) & (j.actual >= .25)
                 & j.status.isin(['on_time', 'late'])].sort_values('arrival')
    contested = set(y['quotes'].query('public and n_registered >= 2').job_id)
    multiple = eligible[eligible.job_id.isin(contested)]
    return (multiple if len(multiple) else eligible).iloc[0]


def electricity_paths(p):
    """Independent copies of the simulator and auditor's base-price arrays."""
    offset = int(p.offset_h)*4
    left, right = offset+int(CUT*4), offset+int(HOURS*4)
    source = supply.power_data().copy()
    audit = gridcheck._external().copy()
    source[left:right, 1] += 60.
    audit[left:right, 1] += 60.
    source.flags.writeable = audit.flags.writeable = False
    return source, audit


class TestCausality(unittest.TestCase):
    def _replays(self, dataset):
        p = next(SimpleNamespace(**row) for row, a, dc, opp in run.jobs('smoke')
                 if row['dataset'] == dataset and row['seed'] == SEED and a == 'joint')
        x = run.e.v.inputs(dataset, p.offset_h, SEED, HOURS).copy()
        hw_choice = run.e.alternatives(dataset, p.offset_h)[p.layout]
        out = dict(window=p.window, offset_h=int(p.offset_h), seed=SEED, layout=p.layout,
                   hours=HOURS, source=run.fingerprint(),
                   diagnostic_hash=run.e.digest(Path(__file__)),
                   policy='joint', arrivals=int((x.arrival >= 0).sum()), snapshot_every=1)
        # Only the frequency of logging changes. All offers have a full observation.
        with run.e.layout_in_worker(dataset, p.offset_h, hw_choice) as (hw, cpu), \
                patch.dict(run.CONFIG, snapshot_every=1):
            def replay(data):
                return verify(self, run.play(data, p, hw, cpu, HOURS, ['joint']*4, True))
            base = replay(x)
            y, audit, _ = base
            out['baseline_audit'] = audit
            out['repeat'] = compare(self, base, replay(x))
            later, n = changed_future(x)
            self.assertEqual(run.e.partition(x, SEED, p.offset_h),
                             run.e.partition(later, SEED, p.offset_h))
            other = replay(later)
            out['future_orders'] = dict(changed_arrivals=n, **compare(self, base, other, CUT))
            self.assertFalse(y['orders'].time.equals(other[0]['orders'].time))
            del other

            task = public_target(y)
            z = x.copy(deep=True)
            target = z.job_id.astype(str) == str(task.job_id)
            self.assertEqual(int(target.sum()), 1)
            z.loc[target, 'actual'] *= .5
            pd.testing.assert_frame_equal(x.drop(columns='actual'), z.drop(columns='actual'),
                                          check_exact=True)
            shorter = replay(z)
            new = shorter[0]['jobs'].set_index('job_id').loc[task.job_id]
            self.assertEqual(new.start, task.start)
            self.assertAlmostEqual(new.end-task.start, task.actual*.5)
            self.assertLess(new.end, task.end)
            self.assertGreater(new.end, task.arrival)
            self.assertGreater(len(y['quotes'].query('public')[lambda a: a.job_id==task.job_id]), 0)
            out['hidden_runtime'] = dict(job_id=str(task.job_id), submitted_h=float(task.arrival),
                started_h=float(task.start), original_finished_h=float(task.end),
                modified_finished_h=float(new.end), old_runtime_h=float(task.actual),
                new_runtime_h=float(new.actual), **compare(self, base, shorter, float(new.end)))
            del shorter

            # Keep grid feasibility, background demand and the complete 15-minute
            # settlement algorithm unchanged. The independent auditor checks this
            # altered external input rather than the original history.
            prices, external = electricity_paths(p)
            with patch.object(supply, 'power_data', lambda: prices), \
                    patch.object(gridcheck, '_external', lambda: external):
                shock = replay(x)
            market = shock[0]['grid']
            exposed = market.q.between(int(4*CUT), int(4*HOURS)-1)
            np.testing.assert_allclose((market.base_price-y['grid'].base_price)[exposed], 60.)
            np.testing.assert_allclose((market.base_price-y['grid'].base_price)[~exposed], 0.)
            out['future_grid'] = dict(extra_AUD_per_MWh=60., altered_quarters=int(exposed.sum()),
                **compare(self, base, shock, CUT+.25))
        ROOT.mkdir(exist_ok=True)
        run.e.write(ROOT/f'{dataset}.json', out)
        print(dataset, {key: out[key]['public_quote_count'] for key in
                        ['repeat', 'future_orders', 'hidden_runtime', 'future_grid']}, flush=True)

    def test_kestrel(self):
        self._replays('kestrel')

    def test_alibaba(self):
        self._replays('alibaba')


if __name__ == '__main__':
    unittest.main(verbosity=2)
