"""Execution invariants for the shared physical environment."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from dispatch import Dispatch


def sample(owners, arr, runtime, n=2, T=24):
    m = len(owners)
    a = np.asarray(arr, dtype=float)
    return SimpleNamespace(
        owner=np.array(owners), arr=a, runtime=np.array(runtime, dtype=float), n=m,
        T=T, cpu=np.full(n, 4), cap=np.ones(n, int), id=np.arange(m),
        cpu_req=np.ones(m, int), pred=np.ones(m), idle=np.full(n, 0.001),
        beta=np.full(n, 0.002), data=np.ones(m), due=a + 2., deadline=a + 3.,
        mobile=np.ones(m, bool), revenue=np.full(m, 3.),
        fine0=np.full(m, 1.), fine1=np.full(m, 3.), dead=np.full(m, 8.)
    )


def plan(s):
    n = len(s.cap)
    return dict(w=np.zeros((24, n, n)), p=np.zeros((24, n, n)),
                confirmed=np.tile(s.idle, (24, 1)), delay=np.zeros((24, n)))


def test_reservation_and_borrowing():
    s = sample([0, 1], [0, 0], [0.75, 0.25])
    r = plan(s)
    r["confirmed"][:, 1] += s.beta[1]
    d = Dispatch(s, 0.004)
    d.allocate(0, r)
    busy, j = d.ledger()
    np.testing.assert_allclose(j.start, [0.25, 0.])
    np.testing.assert_allclose(j.grid_wait, [0.25, 0.])
    np.testing.assert_allclose(busy[0], [0.75, 0.25])
    np.testing.assert_allclose(d.diagnostics["borrowed_h"][0], [0.75, 0.])
    assert d.diagnostics["blocked_h"].sum() == 0.25
    assert d.diagnostics["instant_peak"].max() == 0.004
    assert np.isclose(d.diagnostics["event_mwh"].sum(), 0.002 * 24 + 0.002)


def test_calendar_day_and_causal_history():
    s = sample([0, 1, 0], [23.5, 23.75, 25], [2, 25, 0.5], T=48)
    d = Dispatch(s, 0.004)
    d.allocate(0, plan(s))
    clone = deepcopy(d)
    assert clone.next_job == d.next_job == 2
    alt = deepcopy(s)
    # Running duration and tomorrow's unreleased order cannot enter today's bids.
    alt.runtime[0] = 30
    alt.pred[2] = 500
    alt.owner[2] = 1
    e = Dispatch(alt, 0.004)
    e.allocate(0, plan(alt))
    np.testing.assert_equal(d.booked(24), e.booked(24))
    np.testing.assert_equal(d.start, e.start)
    np.testing.assert_equal(d.diagnostics["instant_peak"][:24], e.diagnostics["instant_peak"][:24])
    d.allocate(24, plan(s))
    busy, j = d.ledger()
    np.testing.assert_allclose(busy[23:26, 0], [0.5, 1., 0.5])
    np.testing.assert_allclose(j.start[:2], [23.5, 25.5])
    assert np.isnan(j.start[2]) and not j.completed[2]
    assert j.worked[1] == 22.5 and j.worked[2] == 0
    assert j.fine[1] == j.fine[2] == 8
    assert clone.clock == 24 and clone.next_job == 2


def test_quota_payment_and_delay():
    s = sample([1, 1, 1], [0, 1, 1.5], [0.5, 0.75, 1.], n=3)
    s.pred[1] = 2
    s.due += 1
    s.deadline += 1
    r = plan(s)
    r["w"][:2, 1, 2] = [0.5, 1.5]
    r["w"][:2, 2, 1] = [-0.5, -1.5]
    r["p"][:2, 1, 2] = r["p"][:2, 2, 1] = [3., 5.]
    r["delay"][1, 1] = 1
    d = Dispatch(s)
    d.allocate(0, r)
    _, j = d.ledger()
    np.testing.assert_equal(j.executor.to_numpy(), [2, 3, 2])
    np.testing.assert_allclose(j.amount, [0., 4.5 * 0.75, 0.])
    assert d.estimated.sum() == 2
    assert j.delay[1] > 0 and j.external[1] > 0
    assert j.deferral[2] == 1 and j.start[2] == 2.5


def test_cpu_constraint_and_one_fine():
    s = sample([0, 0, 0], [0, 0, 0], [1., 1.5, 3.], n=1)
    s.cap[0] = 2
    s.cpu_req[:] = 3
    d = Dispatch(s)
    d.allocate(0, plan(s))
    _, j = d.ledger()
    np.testing.assert_allclose(j.start, [0., 1., 2.5])
    np.testing.assert_allclose(j.fine, [0., 2., 8.])
    assert d.diagnostics["blocked_h"].sum() == 0


def test_supply_below_idle_and_no_room_for_gpu():
    s = sample([0], [0], [1.])
    with pytest.raises(ValueError):
        Dispatch(s, 0.001)
    d = Dispatch(s, 0.003)
    d.allocate(0, plan(s))
    _, j = d.ledger()
    assert d.diagnostics["blocked_h"].sum() == 24
    assert j.fine[0] == 8 and not j.completed[0] and j.worked[0] == 0


def test_no_preemption_and_competing_demands():
    s = sample([2, 1, 0], [0, 0.1, 0.1], [1.5, 0.5, 0.5], n=3)
    s.beta[0] = 0.001
    r = plan(s)
    r["confirmed"][1, 0] += 0.001
    r["confirmed"][1, 1] += 0.002
    d = Dispatch(s, 0.006)
    d.allocate(0, r)
    _, j = d.ledger()
    np.testing.assert_allclose(j.start, [0., 1.5, 0.1])
    assert np.isclose(d.diagnostics["blocked_h"].sum(), 1.4)
    assert np.isclose(d.diagnostics["instant_peak"].max(), 0.006)


@pytest.mark.parametrize('dataset', ['kestrel', 'alibaba'])
def test_replay_with_and_without_firm_limit(dataset):
    """Re-run both event engines from inputs, without loading legacy outcomes."""
    from src.workload import Dispatch as Legacy, scenario

    s = scenario(dataset, 101, "B", .75)
    # The 52% headroom case tests only physical invariants. It is never used
    # to choose or update the separate experimental capacity calibration.
    firm = s.idle.sum() + (s.cap @ s.beta) * .52
    a, b, c = Legacy(s), Dispatch(s), Dispatch(s, firm)
    r = plan(s)
    old = dict(w=np.zeros((24, 6)), p=np.zeros((24, 6)), delay=r['delay'])
    for t in range(0, s.T, 24):
        np.testing.assert_allclose(a.booked(t), b.booked(t))
        a.allocate(t, old)
        b.allocate(t, r)
        c.allocate(t, r)
    busy_a, ledger_a = a.ledger()
    busy_b, ledger_b = b.ledger()
    np.testing.assert_allclose(busy_a, busy_b)
    assert ledger_b[ledger_a.columns].equals(ledger_a)
    busy_c, ledger_c = c.ledger()
    assert len(ledger_c) == s.n and ledger_c.id.is_unique
    assert c.diagnostics["instant_peak"].max() <= firm + 1e-12
    assert c.diagnostics["blocked_h"].sum() > 0
    assert np.isclose(busy_c.sum(), ledger_c.worked.sum())
