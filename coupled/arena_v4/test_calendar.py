"""Hand-verifiable fixtures and a seeded independent discrete-time oracle."""
from dataclasses import FrozenInstanceError
from math import inf, nan, nextafter
import random

import pytest

from arena_v4.calendar_ops import Calendar, Span


def test_previous_two_hour_no_trade_case():
    def make(transferable):
        job = dict(jid="A", start=0, gpu=1, cpu=2, end=2, transferable=transferable)
        cal = Calendar(1, 2)
        cal.reserve(Span(job["jid"], job["start"], job["end"], job["gpu"], job["cpu"]))
        assert not cal.fits(1, 2, 1, 2)
        assert cal.earliest(0, 1, 4, 1, 2) == 2
        return cal.profile(0, 1, 2)
    assert make(True) == make(False) == ((1., 2.), (1., 2.))


def test_no_splitting_or_staggered_multigpu():
    c = Calendar(3, 16, [Span("x", 0, 1, 2, 8), Span("y", 1, 2, 2, 8)])
    # 2 card-hours left, but no full hour with two free cards.
    assert c.usage(0, 2) == (4, 16)
    assert not c.fits(0, 1, 2, 1)
    assert c.earliest(0, 1, 2, 2, 1) is None
    assert c.earliest(0, 1, inf, 2, 1) == 2
    assert c.fits(0, 2, 1, 8)
    c.reserve(Span("z", .5, 2.5, 1, 8))
    assert c.at(1) == (3, 16)
    assert c.at(2) == (1, 8)
    c.remove("y")
    assert c.at(1) == (1, 8)
    assert c.earliest(0, 1, 2, 2, 1) == 1


def test_cpu_and_safe_time_backfill():
    c = Calendar(5, 8, [Span(1, -.5, .3125, 1, 8), Span(2, 1.75, 3., 5, 4)])
    assert c.at(-.5) == (1, 8)
    assert c.at(.3125) == (0, 0)
    assert c.earliest(0., .75, 2., 3, 3) == .3125
    assert c.earliest(0., 1.5, 3., 1, 1) is None
    assert c.fits(.3125, 1.75, 5, 8)
    assert not c.fits(.3125, nextafter(1.75, inf), 5, 8)
    assert not c.fits(1., 1.25, 6, 1)
    assert c.candidates(1., 1., 3., 2, 9) == ()


def test_immutability_duplicate_overbooking_and_release():
    a = Span(1, -1, 2, 1, 4)
    c = Calendar(2, 4)
    c.reserve(a)
    frozen = c.snapshot()
    with pytest.raises(FrozenInstanceError):
        frozen[0].end = 1.
    with pytest.raises(ValueError):
        c.reserve(Span(1, 2, 4, 1, 0))
    with pytest.raises(ValueError):
        c.reserve(Span(2, 0, 4, 1, 1))
    with pytest.raises(ValueError):
        Calendar(3, 10, [a, a])
    with pytest.raises(ValueError):
        Calendar(3, 7, [a, Span(2, 0, 3, 1, 4)])
    assert c.snapshot() == frozen
    branch = Calendar(c.gpus, c.cpus, frozen)
    assert branch.remove(1) == a
    assert c.at(.75) == (1, 4)
    assert branch.at(.75) == (0, 0)
    assert c.remove(1) == a
    with pytest.raises(KeyError):
        c.remove(1)
    assert not c.snapshot()
    assert frozen == (a,)


@pytest.mark.parametrize("bad", [
    (1, 1., 1., 1, 1), (1, 2., 1., 1, 1), (1, nan, 1., 1, 1),
    (None, 0, 1, 1, 1), (1, 0, inf, 1, 1), (1, 0, 1, 1.5, 1), (1, 0, 1, 0, 1), (1, 0, 1, 1, -1),
])
def test_invalid_span(bad):
    with pytest.raises(ValueError):
        Span(*bad)


def test_non_aligned_commitment_and_estimated_work():
    c = Calendar(2, 8, (Span(3, 1.2, 2.7, 2, 3),))
    starts = c.candidates(.1, .5, 3.2, 1, 2, step=.25, execution=.375)
    assert starts == pytest.approx((.1, .125, .25, .375, .5, .625, .7, 2.7))
    assert all(c.fits(t, t+.5, 1, 2) for t in starts)
    assert not c.candidates(1.2, .5, 2.7, 1, 0)
    assert c.earliest(.9, .5, 3.2, 1, 0) == 2.7


def test_work_conservation_for_arbitrary_meter_grids_and_crossing_horizon():
    spans = (Span("a", -.3, 1.25, 2, 4), Span("b", .9, 2.12, 1, 4),
             Span("c", 2.15, 30, 4, 12))
    c = Calendar(4, 16, spans)
    for step, n in [(1,24),(.25,96),(1/12,288),(.01,2400)]:
        profile = c.profile(0,step,n)
        for unit, totals in zip(("gpu","cpu"), zip(*profile)):
            work = sum(getattr(s, unit)*(min(24,s.end)-max(0,s.start)) for s in spans)
            assert sum(totals) == pytest.approx(work, abs=1e-10)
    assert c.usage(24,30) == (24.,72.)
    assert c.usage(-.3,0) == pytest.approx((.6,1.2))


def test_randomized_oracle():
    rng = random.Random(719)
    slots = 96
    c = Calendar(8, 48)
    committed = {}
    ledger = [[0, 0] for _ in range(slots)]
    for step in range(800):
        a = rng.randrange(slots)
        length = rng.randint(1, min(20, slots-a))
        g = rng.randint(1, 9)
        v = rng.randint(0, 50)
        valid = [x+g<=8 and y+v<=48 for x,y in ledger]
        possible = [t/8 for t in range(a, slots-length+1) if all(valid[t:t+length])]
        starts = c.candidates(a/8, length/8, slots/8, g, v, step=.125)
        assert list(starts) == possible
        expected = possible[0] if possible else None
        assert c.earliest(a/8, length/8, slots/8, g, v) == expected
        assert c.fits(a/8,(a+length)/8,g,v) == (a/8 in starts)
        if committed and rng.random()<.3:
            k = rng.choice(list(committed))
            s = committed.pop(k)
            assert c.remove(k) == s
            sign = -1
        elif possible:
            s = Span(step, expected, expected+length/8, g, v)
            c.reserve(s)
            committed[step] = s
            sign = 1
        else:
            continue
        for k in range(int(s.start*8),int(s.end*8)):
            ledger[k][0] += sign*s.gpu
            ledger[k][1] += sign*s.cpu
        assert c.usage(0, slots/8) == tuple(sum(d)/8 for d in zip(*ledger))
        fresh = Calendar(8,48,c.snapshot())
        for i, counts in enumerate(ledger):
            assert c.at(i/8) == fresh.at(i/8) == tuple(counts)
