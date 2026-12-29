"""Hou et al. (NeurIPS 2026), FP Seller (Adapted), arXiv:2612.08681.

Section 5, Appendix B Algorithm 2. Each seller-cost pair plays its best
response to the other sellers' current empirical mixtures, in sequence.
The returned policy samples empirical frequencies, never a last iterate.
We integrate BOTH costs and strategies exactly in this small game instead
of Monte Carlo sampling 100 rival actions. No real bid is resubmitted.

V5 uses one GPU job, one winner or local fallback. The seller's allocation
model replaces Eq. (3)'s token/quality router with the probability of the
lowest price (uniform splitting of ties) times the survival probability
of a uniform *net* buyer reserve. Reserve is the unknown maximum acceptable
price net of predicted transfer/risk, assumed identical across sellers
in this surrogate. Real V5 ranking, acceptance and billing remain external.
Only roster size/order, own effective break-even price, declared priors
and an independent uniform draw are required. All grid values and priors
are ratios to a positive, public unit-price reference.
"""
from dataclasses import dataclass
from functools import lru_cache
import json
from math import fsum, isfinite
from numbers import Integral


@dataclass(frozen=True, slots=True)
class Profile:
    # policy[seller][cost type][action], win[seller][action]. Immutable
    # tuples let controllers reuse a public table without sharing state.
    policy: tuple
    win: tuple
    residual: float
    bids: tuple
    costs: tuple
    rounds: int


def _wins(others, accept):
    """Integrate all rival bid profiles, with uniform allocation on ties."""
    if not others:
        return accept
    # A bid can win only against higher or equal bids. With at most two
    # rivals a tie gives 1/2 or 1/3 of the conditional win probability.
    out = [0.] * len(accept)
    high = high2 = 0.
    for a in reversed(range(len(out))):
        equal = others[0][a]
        if len(others) == 1:
            chance = high + equal / 2
        else:
            equal2 = others[1][a]
            chance = (high * high2 + (high * equal2 + equal * high2) / 2
                      + equal * equal2 / 3)
            high2 += equal2
        out[a] = accept[a] * chance
        high += equal
    return tuple(out)


def _grid(values, label):
    grid = tuple(float(x) for x in values)
    if (not grid or not all(map(isfinite, grid)) or grid[0] < 0
            or any(b <= a for a, b in zip(grid, grid[1:]))):
        raise ValueError(f"{label} need increasing, finite nonnegative values")
    return grid


def solve_fp(n, *, rounds=2000, bids=(.8, .9, 1., 1.1),
             costs=(.2, .4, .6, .8, 1.), reserve=(.5, 1.5)):
    """Solve a normalized game. The cost grid has an iid uniform prior.

    Default sweeps and four discount factors follow the paper. The five
    rescaled cost levels and buyer reserve are explicit V5 assumptions.
    The certificate applies only to this finite model, not live V5.
    """
    if not isinstance(n, Integral) or not 1 <= n <= 3:
        raise ValueError("V5 expects one to three registered sellers")
    if not isinstance(rounds, Integral) or rounds < 1:
        raise ValueError("Expected positive integer number of FP sweeps")
    if len(reserve) != 2:
        raise ValueError("Need two endpoints for the uniform buyer reserve")
    return _solve(n, rounds, _grid(bids, 'bids'), _grid(costs, 'costs'),
                  _grid(reserve, 'reserve'))


@lru_cache(maxsize=64)
def _solve(n, rounds, bids, costs, reserve):
    lo, hi = reserve
    accept = tuple(max(0., min(1., (hi - b) / (hi - lo))) for b in bids)
    m = len(bids)
    counts = [[[0] * m for _ in costs] for _ in range(n)]
    # Before a seller's first response every type's mixture is uniform.
    marginal = [(1 / m,) * m for _ in range(n)]
    totals = [[0] * m for _ in range(n)]
    margins = [tuple(b - c for b in bids) for c in costs]

    def win(i):
        return _wins(marginal[:i] + marginal[i+1:], accept)

    for r in range(1, rounds + 1):
        for i in range(n):
            # Updating one type cannot change another type's opponents.
            # Later sellers see this seller's updated marginal immediately.
            w = win(i)
            for j, margin in enumerate(margins):
                best, value = 0, margin[0] * w[0]
                for a in range(1, m):
                    candidate = margin[a] * w[a]
                    if candidate > value + 1e-14:  # lowest bid on a tie
                        best, value = a, candidate
                counts[i][j][best] += 1
                totals[i][best] += 1
            # Integrate cost-conditional policies under uniform type prior.
            marginal[i] = tuple(x / (r * len(costs)) for x in totals[i])

    policy = tuple(tuple(tuple(v / rounds for v in row) for row in seller)
                   for seller in counts)
    wins = tuple(win(i) for i in range(n))
    # Appendix G.2. Check all unilateral grid deviations at the final
    # product mixture, including the first seller after later updates.
    residual = 0.
    for i, seller in enumerate(policy):
        for j, mixture in enumerate(seller):
            pay = [p * gain for p, gain in zip(wins[i], margins[j])]
            residual = max(residual, max(pay) - fsum(q * u for q, u in zip(mixture, pay)))
    return Profile(policy, wins, residual, bids, costs, rounds)


def quote_fp(*, dc, registered, cost, ref, draw, **settings):
    """One conditional sample. cost and ref are AUD per contracted GPU-hour.

    Map the seller's effective break-even unit cost to the nearest cost
    type, breaking ties downward and logging off-grid cases. Keep the raw
    FP bid even for a negative real margin. The wrapper enforces the market
    tick. The residual and off-grid incentive are per-unit model values,
    not realized cash flows.
    """
    if not 0 <= draw < 1 or not isfinite(ref) or ref <= 0 or not isfinite(cost):
        raise ValueError("Invalid FP draw, reference price or unit cost")
    roster = tuple(sorted(registered))
    if dc not in roster or len(set(roster)) != len(roster):
        raise ValueError("Need a unique roster including this seller")
    i = roster.index(dc)
    table = solve_fp(len(roster), **settings)
    j = min(range(len(table.costs)), key=lambda k: abs(ref * table.costs[k] - cost))
    mix = table.policy[i][j]
    # Sampling with cumulative counts keeps zero-probability tails empty.
    x = draw * table.rounds
    total = 0
    for a, p in enumerate(mix):
        total += round(p * table.rounds)
        if x < total:
            break
    unit = ref * table.bids[a]
    utility = [(ref * b - cost) * p for b, p in zip(table.bids, table.win[i])]
    expected = fsum(q * u for q, u in zip(mix, utility))
    return unit, {
        'fp_action': a, 'fp_strategy': json.dumps(mix, separators=(',', ':')),
        'fp_cost_type': table.costs[j], 'fp_above_grid': cost > ref * table.bids[-1],
        'fp_below_cost': unit < cost, 'fp_est_margin': unit - cost,
        'fp_win_prob': table.win[i][a], 'fp_expected_margin': expected,
        'fp_continuous_gap': max(0., max(utility) - expected),
        'fp_residual_ratio': table.residual, 'fp_residual': table.residual * ref,
    }
