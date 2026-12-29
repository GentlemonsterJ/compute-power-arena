"""Public IEEE-30 physics. All trajectories are supplied by the caller.

Power contains topology and generation curves only. A forecast can use the
same public physics as a metered interval without access to any meter history.
"""
import numpy as np
from pypower.case30 import case30

from src.grid import C, Transmission


class Power:
    """DC-OPF with hourly MW inputs, radian angles, AUD/MWh prices."""

    def __init__(self, mode="hybrid"):
        if mode not in ("hybrid", "fixed", "opf", "flat"):
            raise ValueError(f"unknown price mode {mode}")
        self.mode = mode
        if mode=="flat":
            from planning import RULES
            self.flat=RULES["flat_aud_per_mwh"]
        self.grid = g = Transmission()
        self.factor = C["base30_MW_at_10000"] / 10000.0
        self.b, self.limits, self.edges = g.b, g.limits, g.edges
        # Avoid silently changing the model if case30 is replaced.
        d = case30()
        branch = d["branch"]
        if (np.any(d["gen"][:, 9] != 0) or np.any(branch[:, 8:10] != 0)
                or np.any(branch[:, 10] != 1) or np.any(d["gen"][:, 7] != 1)):
            raise ValueError("Expected all lines online, no phase/tap control and zero generator minima")
        self.incidence = np.eye(30)[g.edges[:, 0]-1] - np.eye(30)[g.edges[:, 1]-1]
        self.by_angle = self.incidence * (d["baseMVA"]/branch[:, 3, None])
        self.theta_reduced = np.linalg.inv(self.incidence[:, 1:].T @ self.by_angle[:, 1:])
        self._prepare_economic_dispatch()

    def _prepare_economic_dispatch(self):
        # Exact inverse of the piecewise-linear supply curve when no line binds.
        # Bound the domain once, for all future candidate schedules. The box
        # below is for *acceleration*, never a limit or clipping of DC power.
        g = self.grid
        a, b = g.cost.T
        self._lam = np.unique(np.r_[b, b + 2*a*g.cap])
        at_break = ((self._lam[:, None] - b) / (2*a)).clip(0., g.cap)
        self._load = at_break.sum(1)
        self._max_total, self._max_dc = 220., 0.5
        # At a given total load P, each feasible injection profile is a convex
        # combination of background only and replacing min(P,0.5) MW of
        # background with a single DC. Between breakpoints the flows at these
        # vertices are affine in P, so it suffices to verify the endpoints.
        totals = np.unique(np.r_[0., self._max_total, self._max_dc,
                                 self._load[self._load <= self._max_total]])
        lam = np.interp(totals, self._load, self._lam)
        production = ((lam[:, None] - b)/(2*a)).clip(0., g.cap)
        f0 = production @ g.h.T - totals[:, None]*(g.ptdf @ g.dist)
        change = (g.ptdf @ g.dist)[:, None] - g.ptdf[:, g.b]
        f = f0[:, :, None] + np.minimum(totals, self._max_dc)[:, None, None]*change
        self._fast = (np.all(np.diff(self._load) > 0)
                      and np.all(abs(f0) < g.limits - 1e-6)
                      and np.all(abs(f) < g.limits[None, :, None] - 1e-6))
        self._certified_limits = g.limits.copy()

    @staticmethod
    def _inputs(mw, demand, rrp):
        x = np.asarray(mw, dtype=float)
        if x.ndim < 1 or x.shape[-1] != 4:
            raise ValueError("MW must have four DC columns")
        d = np.broadcast_to(np.asarray(demand, dtype=float), x.shape[:-1])
        r = np.broadcast_to(np.asarray(rrp, dtype=float), x.shape[:-1])
        if not (np.isfinite(x).all() and np.isfinite(d).all() and np.isfinite(r).all()):
            raise ValueError("nonfinite load or tariff")
        if (x < -1e-12).any() or (d < 0).any():
            raise ValueError("negative physical load")
        return x, d, r

    def prices(self, mw, demand, rrp):
        """Stateless prices for (...,4) candidate site loads and public forecasts."""
        x, d, r = self._inputs(mw, demand, rrp)
        if self.mode == "flat":return np.full_like(x,self.flat)
        if self.mode == "fixed":
            return np.broadcast_to(r[..., None], x.shape).copy()
        total_dc = x.sum(axis=-1)
        background = d * self.factor
        total = background + total_dc
        safe = ((total_dc <= self._max_dc) & (total <= self._max_total) &
                self._fast & np.array_equal(self.limits, self._certified_limits))
        # np.interp outside the certificate is discarded for the full OPF below.
        v = np.interp(total, self._load, self._lam)
        if self.mode == "hybrid":
            v = r + (v - np.interp(background, self._load, self._lam))
        result = np.broadcast_to(v[..., None], x.shape).copy()
        if not safe.all():
            mask = ~np.ravel(safe)
            result.reshape(-1, 4)[mask] = self.clear(
                x.reshape(-1, 4)[mask], d.ravel()[mask], r.ravel()[mask]
            )["price"]
        return result

    def clear(self, mw, demand, rrp):
        """Full constrained OPF for a batch of independent hours, including metering."""
        x, d, r = self._inputs(mw, demand, rrp)
        if x.ndim != 2 or x.shape[0] < 1:
            raise ValueError("clear expects a nonempty (hours,4) array")
        g = self.grid
        base = (d * self.factor)[:, None] * g.dist
        load = base.copy()
        load[:, self.b] += x
        gen, flow, lmp = g.opf(base, x)
        _, _, lmp0 = g.opf(base, np.zeros_like(x))
        if self.mode == "hybrid":
            node_price = r[:, None] + (lmp - lmp0)
        elif self.mode == "opf":
            node_price = lmp.copy()
        elif self.mode=="flat":
            node_price=np.full_like(lmp,self.flat)
        else:
            node_price = np.broadcast_to(r[:, None], lmp.shape).copy()
        injection = -load
        injection[:, g.gb] += gen
        angle = np.zeros_like(load)
        angle[:, 1:] = injection[:, 1:] @ self.theta_reduced.T
        if (np.max(abs(injection - flow @ self.incidence)) > 1e-5
                or np.max(abs(flow - angle @ self.by_angle.T)) > 1e-5
                or np.max(abs(flow) - self.limits) > 1e-5
                or np.min(gen) < -1e-5 or np.max(gen-g.cap) > 1e-5):
            raise ArithmeticError("infeasible OPF dispatch")
        return dict(price=node_price[:, self.b], node_price=node_price,
                    load=load, base=base, flow=flow, gen=gen, angle=angle,
                    lmp=lmp, lmp0=lmp0, cost=(gen**2 @ g.cost[:, 0] + gen @ g.cost[:, 1]))
