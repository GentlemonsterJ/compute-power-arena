"""Quarter-hour power counterfactuals using only data visible at decision time.

All loads are MW, prices AUD/MWh and candidate cost changes AUD. The network
parameters are public. There is no simulator, demand trace or job truth handle.
"""
from collections import deque
from operator import index

import numpy as np
from gridbench import Grid

N = 96
DT = 0.25
RECENCY = 2.0 ** (-np.arange(N) * DT)


def _paint(array, begin, end, intensity):
    """Add a half-open interval (fractional quarters) to a mean-power vector."""
    x, y = max(0., begin), min(len(array), end)
    if y <= x:
        return
    left, right = int(x), int(y)
    if left == right:
        array[left] += (y - x) * intensity
        return
    array[left] += (left + 1 - x) * intensity
    array[left + 1:right] += intensity
    if y > right:
        array[right] += (y - right) * intensity


class PowerModel:
    """One instance per station. Forecasts never mutate meter or policy state."""

    def __init__(self, idle, beta, cap, cfg=None):
        cfg = cfg or {}
        self.cold_base = float(cfg.get("cold_base", 80.))
        self.local_scale = float(cfg.get("local_share_scale", 1.))
        self.idle, self.beta, self.cap = (np.array(a, dtype=float, copy=True)
                                          for a in (idle, beta, cap))
        for a in (self.idle, self.beta, self.cap):
            if a.shape != (4,) or not np.isfinite(a).all() or np.any(a <= 0):
                raise ValueError("expected positive site ratings for four stations")
        if self.local_scale < 0 or not np.isfinite([self.local_scale, self.cold_base]).all():
            raise ValueError("invalid forecast parameters")
        self.grid = Grid(self.idle, self.beta, self.cap)
        self.history = deque(maxlen=N)

    def publish(self, q, base, prices):
        """Called only on settlement, never with the still-open quarter."""
        q = index(q)
        if self.history and q != self.history[-1][0] + 1:
            raise ValueError("meter closes must be consecutive and unique")
        row = tuple(map(float, prices))
        if len(row) != 4 or not np.isfinite([base, *row]).all():
            raise ValueError("invalid observed price record")
        self.history.append((q, float(base), row))

    def _curves(self, view):
        if self.history and self.history[-1][0] != view.quarter - 1:
            raise ValueError("only use published prices through the preceding quarter")
        # Forecast the exogenous component separately so the network premium
        # is recomputed exactly once. Use V7's one-hour persistence half-life.
        past = np.full((N, 5), self.cold_base)
        if self.history:
            past[-len(self.history):] = [(b, *p) for _, b, p in self.history]
        return past + RECENCY[:, None] * (past[-1] - past)

    def _plan(self, view, awards, horizon, use_awards):
        i, q = view.dc, view.quarter
        # V7 partitions local contracts equally by count. A station uses its
        # own trailing estimated LOCAL arrivals as a proxy for each rival's
        # private business. Explicit public commitments enter only afterwards.
        local_cards = max(0., view.recent_demand / 24.) * self.local_scale
        floor = self.idle + self.beta * np.minimum(self.cap, local_cards)
        mw = np.tile(floor, (horizon, 1))
        mw[:, i] = self.idle[i]
        by_id = {w.id: w for w in view.work}
        for s in view.slots:
            w = by_id.get(s.jid)
            stop = s.end
            if w is not None:
                predicted_end = (w.start if w.start is not None else s.start) + w.est
                # When a running job has overrun its estimate, use the visible
                # booking extension rather than looking up its actual end time.
                if predicted_end > view.now:
                    stop = min(stop, predicted_end)
            _paint(mw[:, i], s.start * 4 - q, stop * 4 - q, self.beta[i] * s.gpu)

        rival = np.zeros_like(mw)
        if use_awards:
            for a in awards:
                if a['now'] > view.now:
                    raise ValueError("future market notice")
                d, start = a['winner'], a['start']
                if d is None or d == i or start is None:
                    continue
                stop = min(start + a['est'], a['hard'])
                if stop > q * DT and start < (q + horizon) * DT:
                    _paint(rival[:, d], start * 4 - q, stop * 4 - q,
                           a['gpu'] * self.beta[d])
            # Only estimated rival load is bounded. No real usage is clipped.
            np.minimum(rival, np.maximum(0., self.grid.full - mw), out=rival)
            mw += rival
        return mw, rival

    def _increment(self, i, mw, prices, base, left, right, power):
        """Exact repricing of the site's full bill, including existing business.

        One prefix sum handles all full quarters. At most two partial quarters
        per candidate require a separate dispatch, including very short jobs.
        """
        n = len(mw)
        a = left.astype(int)
        b = np.ceil(right).astype(int) - 1
        same = a == b
        f = np.where(same, right-left, (a+1)-left)
        g = np.where(same, 0., right-b)
        rows = np.concatenate((np.arange(n), a, b))
        added = np.concatenate((np.full(n, power), f*power, g*power))
        trial = mw[rows]
        trial[:, i] += added
        # A full-quarter placeholder may be infeasible outside every candidate.
        # Check actual candidate occupancy, never use or clip a violating plan.
        bad = trial[:, i] > self.grid.full[i] + 1e-10
        prefix = np.r_[0, bad[:n].cumsum()]
        lo = np.minimum(a+1, b)
        if bad[n:].any() or np.any(prefix[b] != prefix[lo]):
            raise ValueError("candidate exceeds the site's rated capacity")
        trial[bad, i] = mw[rows[bad], i]
        after = base[rows] + self.grid._shadow(trial)[1][:, i]
        direct = added * after * DT
        bill = direct + mw[rows, i] * (after - prices[rows, i]) * DT

        def total(y):
            prefix = np.r_[0., y[:n].cumsum()]
            return prefix[b] - prefix[lo] + y[n:n+len(a)] + y[n+len(a):]
        return total(bill), total(direct)

    def predict(self, view, awards, starts, est, gpu=1, mode='full'):
        if mode not in ('full', 'no_commit', 'historical'):
            raise ValueError("unknown power forecast")
        starts = np.asarray(starts, dtype=float)
        if (starts.ndim != 1 or not np.isfinite(starts).all() or
                np.any(starts < view.now-1e-9) or not np.isfinite(est) or est <= 0
                or not 0 < gpu <= self.cap[view.dc]):
            raise ValueError("invalid execution request")
        left = np.maximum(0., 4*starts - view.quarter)
        right = left + 4*est
        horizon = max(N, int(np.ceil(right.max(initial=0.))))
        curves = self._curves(view)
        base = np.resize(curves[:, 0], horizon)
        mw, rival = self._plan(view, awards, horizon, mode == 'full')
        i = view.dc
        power = gpu * self.beta[i]
        # V7's raw marginal energy estimate; callers can subtract this from
        # their original menu to preserve the independent reservation charge.
        p = np.resize(np.asarray(view.prices), horizon)
        c = np.r_[0., p.cumsum()] * DT
        x = np.arange(horizon+1)
        hist_cost = power * (np.interp(right, x, c) - np.interp(left, x, c))
        if mode == 'historical':
            prices = curves[:, 1:]
            prices[:, i] = view.prices
            cost, direct = hist_cost.copy(), hist_cost.copy()
        else:
            prices = base[:, None] + self.grid._shadow(mw)[1]
            cost, direct = self._increment(i, mw, prices, base, left, right, power)
        return dict(cost=cost, direct=direct, hist_cost=hist_cost, base=base[:N], prices=prices[:N],
                    mw=mw[:N], rival=rival[:N], mode=mode)

    def chosen(self, view, result, start, est, gpu=1):
        """Forecast including the candidate, restricted to the next 96 slots."""
        if result['mode'] == 'historical':
            return result['prices'].copy()
        x = result['mw'].copy()
        i = view.dc
        _paint(x[:, i], start*4-view.quarter, (start+est)*4-view.quarter, self.beta[i]*gpu)
        if np.any(x[:, i] > self.grid.full[i]+1e-10):
            raise ValueError("candidate exceeds the site's rated capacity")
        return result['base'][:, None] + self.grid._shadow(x)[1]
