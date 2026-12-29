"""Independent finite-game checks for the adapted Hou policy."""
from itertools import product
from math import prod
import json

import numpy as np
import pytest

from .fp import quote_fp, solve_fp


def brute_force(n, rounds, bids, costs, reserve):
    """Enumerate every combination of rival types AND actions directly."""
    lo, hi = reserve
    counts = np.zeros((n, len(costs), len(bids)))
    policies = np.full_like(counts, 1 / len(bids))

    def values(i, c):
        returns = np.zeros(len(bids))
        rivals = [j for j in range(n) if j != i]
        states = list(product(range(len(costs)), range(len(bids))))
        for trace in product(states, repeat=len(rivals)):
            prob = prod(policies[j, k, a] / len(costs)
                        for j, (k, a) in zip(rivals, trace))
            for a, bid in enumerate(bids):
                prices = [bid] + [bids[b] for _, b in trace]
                if bid > min(prices):
                    continue
                accepted = max(0., min(1., (hi - bid) / (hi - lo)))
                returns[a] += prob * accepted * (bid - c) / prices.count(bid)
        return returns

    for r in range(1, rounds + 1):
        for i in range(n):
            for k, cost in enumerate(costs):
                u = values(i, cost)
                best = np.flatnonzero(u >= u.max() - 1e-14)[0]
                counts[i, k, best] += 1
                policies[i, k] = counts[i, k] / r
    gap = 0.
    for i in range(n):
        for k, cost in enumerate(costs):
            u = values(i, cost)
            gap = max(gap, u.max() - policies[i, k] @ u)
    return policies, gap


@pytest.mark.parametrize("n", [1, 2, 3])
def test_solver_against_direct_enumeration(n):
    game = dict(rounds=6, bids=[.4, .7, 1.1, 1.6], costs=[.1, .5, .9],
                reserve=[.5, 1.5])
    check, gap = brute_force(n, **game)
    table = solve_fp(n, **game)
    np.testing.assert_allclose(table.policy, check, atol=1e-14)
    assert table.residual == pytest.approx(gap, abs=1e-13)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_equal_split_and_reserve(n):
    # Reserve is U(.5,1.5). Bid .8 is accepted 70% of the time.
    profile = solve_fp(n, bids=[.8], costs=[.25])
    np.testing.assert_allclose(profile.win, np.full((n, 1), .7 / n))
    assert profile.residual == 0


def test_one_seller_lowest_maximizer_and_high_reserve_exclusion():
    # Cost .2. Both .8 and .9 have (bid-cost) * P(accept) = .42.
    table = solve_fp(1, bids=[.8, .9, 1.5, 2.5], costs=[.2])
    assert table.policy[0][0] == (1., 0., 0., 0.)
    assert table.win[0][2:] == (0., 0.)


def test_quote_is_one_reproducible_draw_of_empirical_policy():
    args = dict(dc=0, registered=(1, 0), cost=.064, ref=.08)
    early, trace = quote_fp(draw=0., **args)
    late, later_trace = quote_fp(draw=.2, **args)
    assert json.loads(trace['fp_strategy']) == [0., 1/2000, 1999/2000, 0.]
    assert early == pytest.approx(.072)
    assert late == pytest.approx(.08)
    assert (late, later_trace) == quote_fp(draw=.2, **args)
    assert trace['fp_residual'] == pytest.approx(.08 * solve_fp(2).residual)
    assert trace['fp_win_prob'] == pytest.approx(.24)


def test_private_effective_cost_extremes_do_not_modify_table():
    args = dict(dc=0, registered=(0, 1, 2), ref=.08, draw=.15)
    high, trace = quote_fp(cost=1., **args)
    low, trace_low = quote_fp(cost=-.01, **args)
    assert trace['fp_above_grid'] and trace['fp_below_cost']
    assert trace['fp_est_margin'] == high - 1.
    assert not trace_low['fp_below_cost']
    assert low == pytest.approx(.064)
    assert quote_fp(cost=1., **args) == (high, trace)


@pytest.mark.parametrize('n', [1, 2, 3])
def test_common_grid_never_accepts_above_reserve(n):
    table = solve_fp(n, bids=[.25, .5, .75, 1., 1.25, 1.75, 2.5, 3.75])
    assert all(w[-3:] == (0., 0., 0.) for w in table.win)
    assert table.residual * .08 < .0001
    assert np.allclose(np.sum(table.policy, axis=2), 1)


def test_invalid_game_and_uniform_inputs():
    for args in (dict(n=4), dict(n=2, bids=[.1, .1]), dict(n=2, rounds=0),
                 dict(n=2, costs=[]), dict(n=2, reserve=[1., 1.])):
        with pytest.raises(ValueError):
            solve_fp(**args)
    with pytest.raises(ValueError):
        quote_fp(dc=0, registered=(1,), cost=.05, ref=.08, draw=.25)
    with pytest.raises(ValueError):
        quote_fp(dc=1, registered=(1,), cost=.05, ref=.08, draw=1.)
