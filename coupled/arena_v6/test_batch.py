"""Synthetic policy and execution tests against the real V5 event loop."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest

from arena_v4.test_engine import order
from arena_v5.engine import Engine
from arena_v5.policies import Rule, menu
from arena_v5.protocol import Dispatch, Offer
from arena_v5.stages import stages
from arena_v5.verify import verify
from .batch import _booked_cost, apply_batch, propose_batch


class Manual(Rule):
    def dispatch(self, v, j):
        return Dispatch(self.c['initial'].get(j.id), j.id.startswith('Q'), 100., 1.)

    def register(self, v, r):
        return self.dc == 0

    def quote(self, v, r, registered):
        return Offer(1., 2., 'firm')

    def accept(self, *args):
        return True


def run(rows, initial, review, gpus=1, cpus=2):
    class Replay(Engine):
        def review(self):
            if self.now == 1:
                review(self)
    c = stages()['risk']
    c.update(hours=6, warm=0, tail=3, initial=initial, batch_limit=6, batch_min_gain=1e-7)
    agents = [Manual(i, 'markup', c) for i in range(4)]
    caps = np.full(4, gpus)
    hw = (caps * .00025, np.full(4, .0005), caps)
    cpu = np.full(4, cpus)
    df = pd.DataFrame(rows)
    df['samples_json'] = '[0.25]'
    engine = Replay(df, hw, cpu, 288, 101, agents, c)
    out = engine.run()
    verify(out['jobs'], out['grid'], out['centers'], hw, cpu, c['hours'], offset=288,
           config=c, source=df, orders=out['orders'], bids=out['bids'], ledger_events=out['ledger'])
    return out


def test_joint_proposal_and_immediate_execution():
    def check(e):
        v = replace(e.view(0), prices=(0.,) * 96)
        for w in v.work:
            opts = menu(v, w.local_contract, e.c, exclude=w.id)
            assert _booked_cost(v, w, e.c) == pytest.approx(dict(opts)[w.booked])
        assert not propose_batch(v, dict(e.c, batch_min_gain=100.))
        proposed = propose_batch(v, e.c)
        assert proposed == (('urgent', 1.), ('loose', 1.25))
        assert apply_batch(e, 0, proposed) == 2
        assert e.running[0]['urgent'].start == 1.
    out = run([order('loose', due=2.75), order('urgent', due=1.25)],
              {'loose': 1.5, 'urgent': 2.}, check)
    assert dict(zip(out['jobs'].job_id, out['jobs'].start)) == {'urgent': 1., 'loose': 1.25}
    assert (out['schedule'].action == 'batch_revision').sum() == 2
    assert (out['schedule'].action == 'start').sum() == 2


def test_atomic_swap_and_no_partial_commit():
    def check(e):
        before = (e.view(0), list(e.events), list(e.changes))
        for changes in [(('A', 1.5), ('B', 1.5)), (('A', 1.25), ('A', 2.)),
                        (('B', 1.75), ('missing', 2.)), (('A', 1.25), ('B', float('nan'))),
                        (('A', 2.8),), (('A', .75),), (('A', 1.5),)]:
            with pytest.raises(ValueError):
                apply_batch(e, 0, changes)
            assert (e.view(0), e.events, e.changes) == before
        e.c['batch_limit'] = 1
        with pytest.raises(ValueError):
            apply_batch(e, 0, (('A', 1.5), ('B', 1.25)))
        e.c['batch_limit'] = 2
        assert apply_batch(e, 0, (('A', 1.5), ('B', 1.25))) == 2
        assert apply_batch(e, 0, (('A', 1.5),)) == 0
    # Two GPUs but only enough CPU for one task at a time.
    out = run([order('A'), order('B')], {'A': 1.25, 'B': 1.5}, check, gpus=2, cpus=1)
    assert (out['jobs'].start == [1.5, 1.25]).all()
    assert (out['jobs'].revisions == 1).all()


def test_standby_rechecked_after_move_and_running_protected():
    def check(e):
        assert 'R' in e.running[0] and e.pending[0]['wait'].booked is None
        with pytest.raises(ValueError):
            apply_batch(e, 0, (('A', 2.), ('R', 2.5)))
        assert apply_batch(e, 0, (('A', 2.),)) == 1
        assert e.running[0]['wait'].start == 1.
    rows = [order('R', est=1.5, actual=1.5), order('A'),
            order('wait', arrival=.9, est=.5, actual=.5)]
    run(rows, {'R': 0., 'A': 1.25}, check, gpus=2)


def test_joint_guard_prevents_displacing_remote_contract():
    def check(e):
        assert e.pending[0]['Q'].booking == 'firm'
        with pytest.raises(ValueError):
            apply_batch(e, 0, (('Q', 1.5),))
        # The two nominal holds end at 1.25. Worst-case overruns would together
        # displace Q, even though *each alone* passes the promise guard.
        with pytest.raises(ValueError):
            apply_batch(e, 0, (('A', 1.), ('B', 1.)))
        assert not e.running[0] and len(e.pending[0]) == 3
        assert apply_batch(e, 0, (('A', 1.),)) == 1
    out = run([order('A'), order('B'), order('Q', owner=1, due=2.5)],
              {'A': 1.5, 'B': 1.5}, check, gpus=2)
    assert out['jobs'].set_index('job_id').loc['Q', 'start'] == 2.
