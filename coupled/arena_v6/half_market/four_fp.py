"""Four registered sellers in the public auction, using the V5 FP game.

The original profile accepts at most three sellers. For four, the allocation
probability must integrate a third rival. Keep the old action grid, cost
distribution, reserve prior, sequential updates and private sampling rule.
Only an immutable public game solution is cached. No global patches.
"""
from functools import lru_cache
from math import fsum, isfinite
from numbers import Integral
import json

from arena_v5.protocol import Offer
from arena_v5.recent.adapter import draw_for
from arena_v5.recent.fp import Profile, _grid
from arena_v6.rights import Manager


def win_against_three(rivals, accept):
    """Weight k equal bids and 3-k higher bids by 1/(1+k)."""
    r1, r2, r3 = rivals
    h1 = h2 = h3 = 0.
    out = [0.] * len(accept)
    for b in reversed(range(len(accept))):
        e1, e2, e3 = r1[b], r2[b], r3[b]
        out[b] = accept[b] * (
            h1*h2*h3 + (e1*h2*h3 + h1*e2*h3 + h1*h2*e3)/2
            + (e1*e2*h3 + e1*h2*e3 + h1*e2*e3)/3 + e1*e2*e3/4
        )
        h1 += e1
        h2 += e2
        h3 += e3
    return tuple(out)


def solve_four(*, rounds=2000, bids=(.8,.9,1.,1.1),
               costs=(.2,.4,.6,.8,1.), reserve=(.5,1.5)):
    if not isinstance(rounds, Integral) or rounds < 1 or len(reserve) != 2:
        raise ValueError("Expected positive sweeps and two reserve endpoints")
    return _solve(rounds, _grid(bids, 'bids'), _grid(costs, 'costs'), _grid(reserve, 'reserve'))


@lru_cache(maxsize=32)
def _solve(rounds, bids, costs, reserve):
    lo, hi = reserve
    accept = tuple(max(0., min(1., (hi-b)/(hi-lo))) for b in bids)
    m = len(bids)
    counts = [[[0]*m for _ in costs] for _ in range(4)]
    marginal = [(1/m,)*m for _ in range(4)]
    totals = [[0]*m for _ in range(4)]
    margins = [tuple(b-c for b in bids) for c in costs]

    def wins(i):
        return win_against_three(marginal[:i] + marginal[i+1:], accept)

    for t in range(1, rounds+1):
        for i in range(4):
            # Sequential best responses, ordering ties by lowest bid as in V5.
            w = wins(i)
            for j, gain in enumerate(margins):
                best, value = 0, gain[0]*w[0]
                for a in range(1, m):
                    candidate = gain[a]*w[a]
                    if candidate > value + 1.e-14:
                        best, value = a, candidate
                counts[i][j][best] += 1
                totals[i][best] += 1
            marginal[i] = tuple(c/(t*len(costs)) for c in totals[i])
    policy = tuple(tuple(tuple(v/rounds for v in row) for row in seller) for seller in counts)
    probs = tuple(wins(i) for i in range(4))
    gap = 0.
    for i, seller in enumerate(policy):
        for j, mix in enumerate(seller):
            pay = [p*gain for p, gain in zip(probs[i], margins[j])]
            gap = max(gap, max(pay) - fsum(q*u for q,u in zip(mix, pay)))
    return Profile(policy, probs, gap, bids, costs, rounds)


def quote_four(*, dc, registered, cost, ref, draw, **settings):
    roster = tuple(sorted(registered))
    if roster != (0,1,2,3) or dc not in roster:
        raise ValueError("Expected four distinct center IDs including self")
    if not 0 <= draw < 1 or not isfinite(ref) or ref <= 0 or not isfinite(cost):
        raise ValueError("Invalid FP draw, reference or unit cost")
    table = solve_four(**settings)
    i = roster.index(dc)
    j = min(range(len(table.costs)), key=lambda k: abs(ref*table.costs[k]-cost))
    mix = table.policy[i][j]
    total = 0
    for a,p in enumerate(mix):
        total += round(p*table.rounds)
        if draw*table.rounds < total:
            break
    unit = ref*table.bids[a]
    utility = [(ref*b-cost)*p for b,p in zip(table.bids, table.win[i])]
    expected = fsum(q*u for q,u in zip(mix,utility))
    return unit, dict(
        fp_action=a, fp_strategy=json.dumps(mix, separators=(',', ':')),
        fp_cost_type=table.costs[j], fp_above_grid=cost>ref*table.bids[-1],
        fp_below_cost=unit<cost, fp_est_margin=unit-cost,
        fp_win_prob=table.win[i][a], fp_expected_margin=expected,
        fp_continuous_gap=max(0.,max(utility)-expected),
        fp_residual_ratio=table.residual, fp_residual=table.residual*ref,
    )


class FourManager(Manager):
    """Drop-in V6 manager, overriding only the new four-seller FP case."""
    def quote(self, v, r, registered):
        if self.method != 'fp' or len(registered) != 4:
            return super().quote(v, r, registered)
        assert self.dc == v.dc and r.id not in self.pending
        start,cost,booking = self.provisional[r.id]
        busy = sum(s.gpu for s in v.slots if s.start <= start < s.end)
        assert 0 <= busy <= v.capacity-r.gpu
        draw = draw_for(self.seed, self.dc, r.id)
        raw, info = quote_four(dc=self.dc, registered=registered, cost=cost/r.hours,
                               ref=self.c['prior_price'], draw=draw, **self.settings['fp'])
        unit = round(raw,12)
        ticks = unit/self.c['tick_aud_per_gpu_h']
        assert abs(ticks-round(ticks)) < 1.e-7
        action = info['fp_action']
        self.provisional.pop(r.id)
        self.decisions.append(dict(
            job_id=r.id, dc=self.dc, method=self.method, owner=r.owner, time=v.now,
            roster=json.dumps(registered), n_registered=len(registered), booking=booking,
            start=start, capacity=v.capacity, busy=busy, est=r.est, hours=r.hours,
            cost_aud=cost, unit_cost=cost/r.hours, draw=draw,
            decision_no=len(self.decisions)+1, updates=len(self.feedback),
            **info, unit_price=unit, raw_price=raw, action=action))
        self.pending[r.id] = (action, v.now)
        return Offer(unit, start, booking)
