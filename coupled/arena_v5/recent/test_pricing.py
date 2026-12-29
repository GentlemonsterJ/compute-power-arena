"""Hand cases for the two price-only adaptations. No access to market state."""
import math

import numpy as np
import pytest

from arena_v5.recent.pricing import EWA, park_price


def test_deng_two_round_case():
    # EWA.md, prices [8, 10, 12]. Only the chosen payoff, 5 then 0, is visible.
    seller = EWA(3, lam=0.5)
    np.testing.assert_array_equal(seller.A, [10., 10., 10.])
    np.testing.assert_allclose(seller.probs(), np.full(3, 1 / 3))
    seller.update(1, 5)
    assert seller.N == 1
    np.testing.assert_allclose(seller.A, [0., 5., 0.])
    np.testing.assert_allclose(seller.probs(), [0.07050946, 0.85898108, 0.07050946])
    seller.update(1, 0)
    assert seller.N == pytest.approx(1.9)
    np.testing.assert_allclose(seller.A, [0., 4 / 1.9, 0.])
    np.testing.assert_allclose(seller.probs(), [0.205542, 0.588916, 0.205542], atol=1e-6)


def test_independent_sellers_and_delayed_feedback():
    first, other = EWA(2, 1), EWA(2, 1)
    pending = first.choose(0.25), first.choose(0.75)
    assert pending == (0, 1)
    assert first.N == 0
    first.update(pending[1], -2)
    first.update(pending[0], 3)
    np.testing.assert_allclose(first.A, [3 / 1.9, -1.6 / 1.9])
    assert first.probs()[0] > 0.5
    assert other.N == 0
    np.testing.assert_allclose(other.probs(), [0.5, 0.5])


def test_softmax_extremes_and_draw_boundaries():
    seller = EWA(4, 1e5)
    assert seller.choose(0) == 0
    assert seller.choose(0.25) == 1
    assert seller.choose(math.nextafter(1., 0.)) == 3
    seller.update(2, 1e6)
    np.testing.assert_array_equal(seller.probs(), [0., 0., 1., 0.])
    assert seller.choose(0.) == seller.choose(math.nextafter(1., 0.)) == 2
    uniform = EWA(2, lam=0)
    uniform.update(1, 1e6)
    np.testing.assert_array_equal(uniform.probs(), [0.5, 0.5])


def test_bad_feedback_cannot_change_seller():
    seller = EWA(2, 1)
    for idx, reward in [(-1, 1), (2, 1), (0, float("nan"))]:
        with pytest.raises(ValueError):
            seller.update(idx, reward)
    assert seller.N == 0
    np.testing.assert_array_equal(seller.A, [10., 10.])
    for u in [1., -0.2, float("nan")]:
        with pytest.raises(ValueError):
            seller.choose(u)


def test_park_equations_and_contract_conversion():
    # Source equation (5) for C(Q+q)-C(Q)=1.2 AUD/h, q=2, Q=3, t=4 h.
    # Revenue rate is 0.5*2*(1+0.2*3) = 1.6 AUD/h. Billed 5, executed 8 GPUh.
    assert park_price(4.8, 3, 2, 4, 5, .5, .2) == pytest.approx(11.2 / 5)
    assert park_price(4.8, 0, 2, 4, 5, .5, .2) == pytest.approx(8.8 / 5)
    assert park_price(4.8, 3, 2, 4, 5, 0, .2) == pytest.approx(4.8 / 5)
    # First calculate net price at negative power prices, floor only in wrapper.
    assert park_price(-2, 0, 1, 1, 1, .5, .2) == pytest.approx(-1.5)
    with pytest.raises(ValueError):
        park_price(4.8, 3, 2, 4, 0, .5, .2)
