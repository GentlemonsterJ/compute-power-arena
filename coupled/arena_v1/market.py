"""Pure primitives for a sealed, reverse first-price auction and belief updates.

Each call to eligible_costs covers one order, after checking its resource and
deadline constraints. Only the platform (or the agent's own hypothetical copy)
sends several bids to the ranking routine. No observations are passed by reference.
"""
from dataclasses import dataclass
from math import isfinite
from numbers import Integral

import numpy as np


@dataclass(frozen=True, slots=True)
class Bid:
    bidder: int
    price: float       # AUD per committed GPU-hour
    start: float       # absolute hour
    finish: float      # estimated completion in absolute hours
    gpu: int
    hours: float       # GPU-hours agreed at sealing time, not realized duration

    def __post_init__(self):
        if not isinstance(self.bidder, Integral) or self.bidder < 0:
            raise ValueError("Invalid bidder id")
        if not isinstance(self.gpu, Integral) or self.gpu <= 0:
            raise ValueError("Invalid GPU count")
        if not all(map(isfinite, (self.price, self.start, self.finish, self.hours, self.payment))):
            raise ValueError("Nonfinite terms")
        if self.price < 0 or self.hours <= 0 or self.start < 0 or self.finish <= self.start:
            raise ValueError("Invalid bid terms")

    @property
    def payment(self):
        return self.price * self.hours


def eligible_costs(bids, fallback, extra):
    """Return all equal-cost minimizers strictly beating the local alternative.

    extra(bid) contains network transfer, customer SLA exposure and any other
    incremental costs to the owner. The fee already spent requesting bids and
    the seller's energy cost are excluded. Negative local cost is possible.
    """
    if not isfinite(fallback) and fallback != float("inf"):
        raise ValueError("Invalid local alternative")
    best = []
    seen = set()
    minimum = fallback
    for bid in bids:
        if bid.bidder in seen:
            raise ValueError("Duplicate sealed bid")
        seen.add(bid.bidder)
        increment = extra(bid)
        total = bid.payment + increment
        if not isfinite(total) or increment < 0:
            raise ValueError("External cost must be nonnegative and finite")
        if total < minimum:
            best = [bid]
            minimum = total
        elif total == minimum and best:
            best.append(bid)
    return tuple(sorted(best, key=lambda b: b.bidder))


def choose(best, rng):
    """Use the actual market RNG only for actual tied winners."""
    if not best:
        return None
    if len(best) == 1:
        return best[0]
    return best[int(rng.integers(len(best)))]


def _weights(values):
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or not a.size or not np.isfinite(a).all() or (a < 0).any() or not a.max() > 0:
        raise ValueError("Invalid scenario weights")
    scaled = a / a.max()
    return scaled / scaled.sum()


def bayes(weights, likelihood):
    """Update on observable events only. If outside support, retain the prior."""
    p = _weights(weights)
    y = np.asarray(likelihood, dtype=float)
    if y.shape != p.shape or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Invalid event likelihood")
    support = (p > 0) & (y > 0)
    if not support.any():
        return p.copy()
    # Keep extremely unlikely, yet possible, events numerically distinguishable.
    v = np.log(p[support]) + np.log(y[support])
    posterior = np.zeros_like(p)
    posterior[support] = np.exp(v-v.max())
    return posterior / posterior.sum()


def expected_values(weights, profits):
    """Action values against a scenario-matched Pass in column zero."""
    w = _weights(weights)
    a = np.asarray(profits, dtype=float)
    if a.ndim != 2 or a.shape[0] != w.size or not a.shape[1] or not np.isfinite(a).all():
        raise ValueError("Expected finite profits indexed by scenario and action")
    return w @ (a - a[:, :1])
