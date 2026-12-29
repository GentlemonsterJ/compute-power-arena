"""Sequential quarter-hour meter; only history() and forecast() are policy signals."""
from collections import deque
from operator import index

import numpy as np

from execute import power_data
from gridbench import Grid, TOL


DAY = 96
DT = 24.0 / DAY
COLD_AUD_MWH = 80.0
RECENCY = 2.0 ** (-np.arange(DAY) / 4.0)


def _int(x):
    if isinstance(x, (bool, np.bool_)):
        raise TypeError("integer clock index required")
    return index(x)


class Supply:
    """Owns the physical grid, history and meter. Never pass the Supply itself to agents.

    offset is the test start in hours into the archive. q counts 15-minute
    slots relative to that start, including negative indices during warm-up.
    The environment supplies integrated physical GPU-hours, with no planned
    reservations substituted for actual use.
    """

    def __init__(self, hw, offset, mode="live"):
        if mode not in ("live", "blind"):
            raise ValueError("mode must be live or blind")
        self.mode = mode
        self._origin = _int(offset) * 4
        self.idle, self.beta, self.cap = (np.array(v, dtype=float, copy=True) for v in hw)
        for v in (self.idle, self.beta, self.cap):
            if v.shape != (4,) or not np.isfinite(v).all() or (v <= 0).any():
                raise ValueError("need four positive site values per hardware attribute")
        if (self.cap != np.floor(self.cap)).any():
            raise ValueError("GPU counts must be whole numbers")
        self.grid = Grid(self.idle, self.beta, self.cap)
        self._next = None
        self._public = deque(maxlen=DAY)
        self._forecast = None
        self.rows = []

    def _check(self, q):
        q = _int(q)
        if self._next is not None and q != self._next:
            raise ValueError(f"next open quarter is {self._next}, got {q}")
        pos = self._origin + q
        if not 0 <= pos < len(power_data()):
            raise IndexError("no AEMO data for this interval")
        return q, pos

    def history(self):
        """Immutable public quotes, oldest to latest, through the last closed slot."""
        return tuple(self._public)

    def forecast(self, q):
        """Return [station][lead] prices from the currently open quarter onward."""
        q, pos = self._check(q)
        if self._forecast is not None:
            return self._forecast
        # All archive observations precede the current quarter, including
        # before the first warm-up settlement. Replace the observed suffix
        # with actual published prices, which can contain reserve premia.
        daily = np.full((DAY, 4), COLD_AUD_MWH)
        prior = min(DAY, pos)
        n = len(self._public)
        if prior > n:
            daily[-prior:DAY-n] = power_data()[pos-prior:pos-n, 1, None]
        if n:
            daily[-n:] = [v for _, v in self._public]
        if not np.isfinite(daily).all():
            raise ValueError("invalid prior prices")
        weight = RECENCY[:, None]
        values = weight * daily[-1] + (1 - weight) * daily
        self._forecast = tuple(tuple(row) for row in values.T.tolist())
        self._next = q
        return self._forecast

    def settle(self, q, busy_h):
        """Close exactly one slot. Return real meter values in both signal modes."""
        q, pos = self._check(q)
        busy = np.asarray(busy_h, dtype=float)
        if busy.shape != (4,) or not np.isfinite(busy).all():
            raise ValueError("four finite GPU-hour readings required")
        if (busy < -1e-9).any() or (busy > self.cap * DT + 1e-9).any():
            raise ValueError("GPU-hour reading outside physical capacity")
        mw = self.idle + self.beta * (busy / DT)
        demand, base_price = power_data()[pos]
        if not np.isfinite([demand, base_price]).all() or demand < 0:
            raise ValueError("invalid external market data")
        result = self.grid.clear(mw[None, :], [demand], [base_price])
        price = result["price"][0]
        bill = price * mw * DT
        imports = mw - result["local"][0]
        balance = (result["utility"][0] + result["backup"][0]
                   - result["base"][0] - mw.sum())
        if (not np.isfinite(bill).all() or abs(balance) > TOL or
                (imports < -TOL).any() or (mw < self.idle - TOL).any()):
            raise ArithmeticError("invalid dispatch or meter balance")

        visible = price if self.mode == "live" else np.full(4, base_price)
        before = result["ratio"][0]
        after = result["actual_ratio"][0]
        row = dict(
            q=q, hour=q*DT, closed_h=(q+1)*DT,
            base_price=float(base_price), demand_mw=float(demand),
            base_mw=float(result["base"][0]), dc_mw=float(mw.sum()),
            utility_mw=float(result["utility"][0]),
            common_limit_mw=float(result["limits"][0, 32]),
            backup_mw=float(result["backup"][0]), shared_mw=float(result["common"][0]),
            balance_mw=float(balance), max_line_pct=float(after.max()*100),
            pre_max_line_pct=float(before.max()*100),
            radial_max_pct=float(after[:32].max()*100),
            radial_before_pct=float(before[:32].max()*100),
            shared_before_pct=float(before[32]*100), shared_after_pct=float(after[32]*100),
            site_before_pct=float(before[33:].max()*100), site_after_pct=float(after[33:].max()*100),
            voltage_min=float(result["voltage"].min()), voltage_max=float(result["voltage"].max()),
            generation_cost=float(result["cost"][0]*DT),
        )
        for field, vector in (
            ("price", price), ("mw", mw), ("busy_h", busy), ("bill", bill),
            ("published", visible), ("premium", price-base_price),
            ("local_mw", result["local"][0]), ("net_mw", imports),
        ):
            row.update({field + str(i): float(v) for i, v in enumerate(vector, start=1)})
        self.rows.append(row)
        self._public.append((q, tuple(visible.tolist())))
        self._next = q + 1
        self._forecast = None
        return {"price": price, "mw": mw, "bill": bill}
