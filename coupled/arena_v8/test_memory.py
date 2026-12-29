import json
import unittest
from dataclasses import replace

from arena_v5.protocol import Notice
from arena_v6.half_pricing.terms import CustomerRequest, Rules
from .memory import Memory


def request(key, now=0.):
    return CustomerRequest(key, -1, 'H100', 1, 4, 1., 2., 1., now, 0., now+5,
                           now+5, now+12, 0., 0., 0., (1., 1.1), rules=Rules(0.1, 1.25))


def sold(key, now=0., winner=1, price=.5, roster=(1, 2)):
    return Notice(key, now, -1, roster, winner, price, now+1 if winner is not None else None)


class TestMemory(unittest.TestCase):
    def test_registration_and_auction_views(self):
        mem = Memory(0)
        r = request('q')
        a = mem.snapshot(0., r)
        b = mem.snapshot(0., r, (0, 1))
        self.assertIsNone(a['roster'])
        self.assertEqual(b['roster'], (0, 1))
        self.assertEqual(a['windows'], b['windows'])
        x = b['windows']['last_8']['rivals']['1']
        self.assertTrue(x['prices']['missing'])
        self.assertIsNone(x['prices']['mean'])
        self.assertIsNone(x['wins_if_registered'])
        json.dumps(b, allow_nan=False)
        mem.announce(r, sold('q'))
        self.assertFalse(b['recent'])
        with self.assertRaises(ValueError):
            mem.snapshot(0., r)
        with self.assertRaises(ValueError):
            mem.announce(r, sold('q'))

    def test_nonparticipant_observes_winner_only(self):
        m = Memory(0)
        m.announce(request('e'), sold('e', roster=(1,), price=1.0))
        m.announce(request('f'), sold('f', winner=None, price=None, roster=()))
        m.announce(request('g'), sold('g', winner=None, price=None, roster=(1, 3)))
        m.announce(request('h'), sold('h', price=.4))
        s = m.snapshot(0., request('later'))
        z = s['windows']['last_8']
        self.assertEqual((z['no_registration'], z['registered_no_sale'],
                          z['single_sales'], z['multi_sales']), (1, 1, 1, 1))
        self.assertEqual(z['rivals']['1']['win_share'], .5)
        self.assertEqual(z['rivals']['1']['wins_if_registered'], 2/3)
        self.assertEqual(z['rivals']['1']['multi_prices']['mean'], .4)
        self.assertLess(z['rivals']['1']['prices']['drift_per_round'], 0.)
        self.assertEqual(z['rivals']['1']['single_prices']['mean'], 1.)
        self.assertIsNone(z['rivals']['2']['prices']['mean'])
        self.assertFalse({'actual', 'customer', 'budget', 'samples', 'private', 'cost'} & set(m.events[0]))
        self.assertEqual([e['seq'] for e in m.events], [1, 2, 3, 4])
        self.assertEqual(len(m.settled), 0)
        s['recent'][0]['winner'] = 9
        self.assertEqual(m.events[0]['winner'], 1)
        self.assertEqual(m.awards[0]['winner'], 1)

    def test_delayed_receipt_and_no_eviction(self):
        m = Memory(0)
        m.record('won', 0., .8, 1., .2, .5, 1.)
        m.announce(request('won'), sold('won', winner=0, price=.8, roster=(0, 1)))
        for k in range(140):
            t = .01*(k+1)
            m.announce(request(str(k), t), sold(str(k), t))
        a = m.snapshot(2., request('later'))
        self.assertEqual(a['windows']['last_128']['n'], 128)
        self.assertEqual(a['windows']['similar_20']['n'], 20)
        self.assertEqual(a['own']['pending_count'], 1)
        self.assertEqual(m.awards[0]['job_id'], 'won')
        self.assertNotIn('reward', a['own']['recent_pending'][0])
        with self.assertRaises(ValueError):
            m.receive('won', 3., 2., True, .8, 0., .04)
        self.assertIn('won', m.pending)
        m.receive('won', 2.1, 2.25, True, .8, .1, .05)
        self.assertFalse(m.pending)
        self.assertEqual(m.settled[0]['time'], 2.25)
        self.assertAlmostEqual(m.settled[0]['reward'], .65)
        self.assertAlmostEqual(m.snapshot(3., request('later'))['own']['mean_error_if_won'], .15)
        with self.assertRaises(ValueError):
            m.receive('won', 2.1, 2.25, True, .8, .1, .05)
        with self.assertRaises(ValueError):
            m.history(2.)
        self.assertEqual(a['own']['receipts'], 0)
        self.assertEqual(len(m.settled), 1)

    def test_feedback_either_order_and_isolation(self):
        m, other = Memory(0), Memory(3)
        for i in (0, 1):
            key = f'a{i}'
            m.record(key, i, .8, i+1., .12, .68, 1.)
            if not i:
                m.receive(key, i, i, False, 0., 0., 0.)
            for site in [m, other]:
                site.announce(request(key, i), sold(key, i, roster=(0, 1, 2)))
            if i:
                m.receive(key, i, i, False, 0., 0., 0.)
        self.assertFalse(m.pending)
        self.assertEqual(m.events, other.events)
        self.assertEqual([e['reward'] for e in m.settled], [0., 0.])
        self.assertEqual(other.settled, [])
        history = m.history(1.)
        history['settled'][0]['reward'] = 1.
        self.assertEqual(m.settled[0]['reward'], 0.)

    def test_wall_clock_and_similarity(self):
        m = Memory(0)
        for i in (0, 6, 24, 72, 73):
            r = request(str(i), i)
            if i == 72:
                r = replace(r, hours=5.)
            if i == 73:
                r = replace(r, rules=Rules(.2, 1.6))
            m.announce(r, sold(str(i), i))
        z = m.snapshot(73., request('next', 73.))['windows']
        self.assertEqual([z[key]['n'] for key in ('last_8','hours_6','hours_24','hours_72','similar_20')],
                         [5, 2, 2, 4, 3])


def replay_archived_feedback():
    """Optional read-only regression against real V7 public quote/receipt pairs."""
    from pathlib import Path
    import numpy as np
    import pandas as pd

    root = Path(__file__).resolve().parents[1] / 'arena_v7/runs/A'
    paths = sorted(root.glob('*/*/*/fp/feedback.parquet'))
    if len(paths) != 20:
        raise ValueError("expected the V7 A FP archive, four windows times five seeds")
    total = wins = delayed = 0
    worst = 0.
    for file in paths:
        agents = [Memory(i) for i in range(4)]
        offers = pd.read_parquet(file.with_name('quotes.parquet')).query('public')
        receipts = pd.read_parquet(file).query('public')
        times = pd.read_parquet(file.with_name('orders.parquet')).query('owner == -1').time.to_numpy()
        if (np.diff(times) < 0).any():
            raise ValueError('unaligned public announcements')
        stream = [(b.time, 0, b) for b in offers.itertuples()]
        stream.extend((f.time, 1, f) for f in receipts.itertuples())
        for now, is_receipt, row in sorted(stream, key=lambda a: a[:2]):
            m = agents[row.dc]
            if not is_receipt:
                m.record(row.job_id, now, row.unit_price, row.start,
                         row.forecast_cost, row.expected_margin, row.hours)
                continue
            m.receive(row.job_id, row.settled, now, row.won, row.paid,
                      row.credit, row.energy_cost)
            latest = m.settled[-1]
            if latest['submitted'] != row.submitted:
                raise ValueError('quote mismatch')
            worst = max(worst, abs(latest['reward'] - row.reward))
            total += 1
            if row.won:
                wins += 1
                lag = np.searchsorted(times, now) - np.searchsorted(times, row.submitted, 'right')
                delayed += int(lag >= 64)
        if any(m.pending for m in agents) or worst > 1e-8:
            raise ValueError('unmatched V7 receipts')
    return dict(paths=len(paths), receipts=total, wins=wins,
                lag_at_least_64=delayed, max_abs_error=worst)


if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['--archive']:
        print(json.dumps(replay_archived_feedback()))
    else:
        unittest.main()
