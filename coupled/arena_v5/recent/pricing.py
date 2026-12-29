"""Private seller calculations for the Arena V5 one-price auction.

References: Deng et al. (2024), doi:10.1016/j.comnet.2024.110850
(preprint equations 13, 15 and 17 as transcribed in EWA.md), and Park
et al. (2024), doi:10.1109/ACCESS.2024.3462499 (equations 4 and 5).
The market wrapper owns order IDs, delayed feedback, bid ticks and RNGs.
"""
from math import isfinite
from numbers import Integral

import numpy as np


class EWA:
    """Deng seller attraction rule, realized payoff only (delta = 0).

    Create a new instance per DC and episode. Decisions do not advance the
    feedback clock. Update once per resolved bid, in order of observation:
    a rejection earns zero, and an award waits for the seller's actual net
    receipt and attributable costs. A pass creates no observation.
    """

    def __init__(self, n: int, lam: float, rho=0.9, phi=0.8, a0=10.0):
        if not isinstance(n, Integral) or n < 1:
            raise ValueError("EWA needs a nonempty action grid")
        if not (0 <= rho <= 1 and 0 <= phi <= 1 and isfinite(lam)
                and lam >= 0 and isfinite(a0)):
            raise ValueError("Invalid EWA coefficients")
        self.lam, self.rho, self.phi = float(lam), float(rho), float(phi)
        self.N = 0.0
        self.A = np.full(n, a0, dtype=float)

    def probs(self) -> np.ndarray:
        """Equation 17. Subtract max before scaling to avoid exp overflow."""
        if self.lam == 0:
            return np.full(len(self.A), 1.0 / len(self.A))
        with np.errstate(over="ignore", under="ignore"):
            weights = np.exp(self.lam * (self.A - self.A.max()))
        return weights / weights.sum()

    def choose(self, u: float) -> int:
        """Sample at an external uniform variate so ties use a separate stream."""
        if not 0 <= u < 1:
            raise ValueError("EWA draw must be in [0, 1)")
        cdf = self.probs().cumsum()
        cdf /= cdf[-1]
        return int(cdf.searchsorted(u, side="right"))

    def update(self, index: int, reward: float) -> None:
        """Equations 13 and 15, with no unobserved strategy reward terms."""
        if not isinstance(index, Integral) or not 0 <= index < len(self.A):
            raise ValueError("Invalid EWA choice")
        if not isfinite(reward):
            raise ValueError("EWA requires a finite settled reward")
        n = self.rho * self.N + 1.0
        a = (self.phi * self.N / n) * self.A
        a[index] += reward / n
        self.N, self.A = n, a


def park_price(cost: float, busy: float, gpu: int, est: float, hours: float,
               kappa: float, alpha: float) -> float:
    """Return the raw adapted Park unit price (AUD per billed GPU-hour).

    cost is V5's whole-order expected increment in AUD, replacing
    [C(Q+q,N) - C(Q,N)] * t. Only the revenue term still needs the
    estimated execution time t. Q = busy is the seller's occupied GPU
    count at the proposed start, q = gpu is the new request. kappa is in
    AUD per executed GPU-hour, alpha in inverse GPUs. Divide the total by
    the contracted hours, which can differ from q * t. Apply the market's
    nonnegative price floor and bid grid in the wrapper.
    """
    if (not all(map(isfinite, (cost, busy, gpu, est, hours, kappa, alpha)))
            or min(busy, kappa, alpha) < 0 or min(gpu, est, hours) <= 0):
        raise ValueError("Invalid Park price inputs")
    premium = kappa * gpu * (1.0 + alpha * busy) * est
    return (cost + premium) / hours
