"""V6 power side. All pricing inputs are per replica. Physical network outputs
are for the full fleet. Power objects retain public engineering data only.
"""
import json
from pathlib import Path

import numpy as np

from power import Power

CFG = json.loads((Path(__file__).resolve().parent / "configs/electricity.json").read_text())


def _extend_uncongested_domain(u, node, dc_bound, total_bound):
    """Certify all feasible spatial allocations at the cap and all breakpoints.
    Evaluation falls back to full OPF for every input outside this polytope.
    """
    g = u.grid
    p = np.unique(np.r_[0., total_bound, dc_bound, u._load[u._load <= total_bound]])
    a, b = g.cost.T
    production = ((np.interp(p, u._load, u._lam)[:, None] - b) / (2*a)).clip(0., g.cap)
    shape = g.ptdf @ g.dist
    f0 = production @ g.h.T - p[:, None] * shape
    change = shape[:, None] - g.ptdf[:, node]
    f = f0[:, :, None] + np.minimum(p, dc_bound)[:, None, None] * change
    if (np.all(np.diff(u._load) > 0) and np.all(abs(f0) < g.limits - 1e-6)
            and np.all(abs(f) < g.limits[None, :, None] - 1e-6)):
        u._max_total = total_bound
        u._max_dc = dc_bound
        u._fast = True
    else:
        u._fast = False


class ReplicaGrid:
    """Exact spatially concentrated, synchronous copies of a representative unit."""
    def __init__(self, scale, fixed=False):
        if not np.isfinite(scale) or int(scale) != scale or scale < 1:
            raise ValueError("Scale must be a positive whole number of physical copies")
        self.scale = int(scale)
        self.mode = "fixed" if fixed else "hybrid"
        self.upstream = u = Power(self.mode)
        self.b, self.limits, self.edges, self.factor = u.b, u.limits, u.edges, u.factor
        self.grid = u.grid
        self.by_angle, self.incidence = u.by_angle, u.incidence
        # Re-certify the new box, do not assume unconstrained operation.
        _extend_uncongested_domain(u, u.b, 4., 215.)

    def prices(self, mw, demand, rrp):
        return self.upstream.prices(self.scale * np.asarray(mw), demand, rrp)

    def clear(self, mw, demand, rrp):
        return self.upstream.clear(self.scale * np.asarray(mw), demand, rrp)


class SharedFeeder:
    """IEEE 30 plus radial spur from upstream bus 8 to substation 35.
    Generator cost is separable: quadratic upstream, piecewise-linear local.
    The exact reduction dispatches the minimum local supply needed unless the
    upstream marginal cost exceeds local cost (explicit error outside domain).
    """
    scale = 1
    tap = 7  # zero-based upstream bus index

    def __init__(self, s, pressure="tight", fixed=False, background_ratio=None):
        self.pressure = pressure
        self.mode = "fixed" if fixed else "hybrid"
        self.upstream = u = Power("opf")
        self.grid = g = u.grid
        self.b = u.b.copy()
        self.factor = u.factor
        self.idle_mw = float(np.sum(s.idle))
        self.busy_mw = float(np.dot(s.beta, s.cap))
        self.full_mw = self.idle_mw + self.busy_mw
        if not (self.idle_mw > 0 and self.busy_mw > 0):
            raise ValueError("Expected positive idle and active power")
        ratio = CFG["conventional_fraction"] if background_ratio is None else float(background_ratio)
        self.bg_factor = self.full_mw * ratio / CFG["reference_demand_mw"]
        if not 0 <= self.bg_factor < self.factor * g.dist[self.tap]:
            raise ValueError("Downstream background may not exceed original bus 8 load")
        self.limit = self.full_mw*CFG["conventional_fraction"] + self.idle_mw + self.busy_mw*CFG["headroom"][pressure]
        self.peak_cap = self.full_mw * CFG["peaker_capacity_multiple"]
        self.peak_price = float(u._lam.max()) * CFG["peaker_cost_multiple"]
        self.emergency_price = float(u._lam.max()) * CFG["emergency_cost_multiple"]
        self.spur_limit = self.full_mw * CFG["spur_capacity_multiple"]
        # Keep public IDs for the centers. The four old buses remain upstream
        # with new IDs 31..34. All external station and bus IDs are 1-based.
        self.old = np.arange(30)
        self.old[self.b] = np.arange(30, 34)
        self.gb = np.r_[self.old[g.gb], 34]
        self.edges = np.vstack((self.old[u.edges-1]+1, [self.tap+1, 35],
                                np.column_stack((np.full(4, 35), self.b+1))))
        self.limits = np.r_[u.limits, self.limit, np.full(4, self.spur_limit)]
        self.incidence = np.eye(35)[self.edges[:, 0]-1] - np.eye(35)[self.edges[:, 1]-1]
        self.by_angle = np.zeros_like(self.incidence)
        self.by_angle[:41, self.old] = u.by_angle
        reactance = np.r_[CFG['feeder_x_pu'], np.full(4, CFG['spur_x_pu'])]
        self.by_angle[41:] = self.incidence[41:] * (100. / reactance[:, None])
        self.x_over_base = reactance / 100.
        # Expected load domain for all dispatches on the supplied NSW1 trace.
        _extend_uncongested_domain(u, [self.tap], 0.5, 220.)

    def _upstream(self, background, extra):
        """DC-OPF at bus 8 after local injection, in original IEEE-30 coordinates."""
        g = self.grid
        net = background[:, None] * g.dist
        net[:, self.tap] += extra
        gen, flow, lmp = g.opf(net, np.zeros((len(net), 4)))
        if np.any(lmp[:, self.tap] >= self.peak_price):
            raise ArithmeticError("Upstream marginal cost exceeds merit-order certificate")
        return net, gen, flow, lmp

    def _primal(self, x, d):
        if np.any(x > self.spur_limit + 1e-10):
            raise ArithmeticError("Spur rating exceeded, outside admissible site load domain")
        conventional = d * self.bg_factor
        total = conventional + x.sum(axis=-1)
        local = np.maximum(0., total - self.limit)
        # The next two terms are the increment at upstream bus 8 after moving
        # 'conventional' behind the feeder, in the two paired clearing problems.
        delta = np.minimum(total, self.limit) - conventional
        no_dc = np.minimum(conventional, self.limit) - conventional
        return conventional, local, delta, no_dc

    def _local_lmp(self, upstream, local):
        # At exact equality use the left (lower) marginal price.
        return np.where(local > self.peak_cap, self.emergency_price,
                        np.where(local > 0, self.peak_price, upstream))

    def _fast_lmp(self, background, delta):
        u = self.upstream
        total = background + delta
        safe = ((total <= u._max_total) & (delta >= 0.) & (delta <= u._max_dc)
                & u._fast & np.array_equal(u.limits, u._certified_limits))
        price = np.asarray(np.interp(total, u._load, u._lam))
        if not safe.all():
            ix = ~np.ravel(safe)
            exact = self._upstream(background.ravel()[ix], delta.ravel()[ix])[-1][:, self.tap]
            price.reshape(-1)[ix] = exact
        return price

    def prices(self, mw, demand, rrp):
        x, d, r = self.upstream._inputs(mw, demand, rrp)
        if self.mode == "fixed":
            return np.broadcast_to(r[..., None], x.shape).copy()
        bg, local, delta, no_dc = self._primal(x, d)
        origin = d * self.factor
        a = self._local_lmp(self._fast_lmp(origin, delta), local)
        b = self._local_lmp(self._fast_lmp(origin, no_dc), np.maximum(0., bg-self.limit))
        return np.broadcast_to((r + (a-b))[..., None], x.shape).copy()

    def clear(self, mw, demand, rrp):
        x, d, r = self.upstream._inputs(mw, demand, rrp)
        if x.ndim != 2 or not len(x):
            raise ValueError("clear requires hourly four-column power")
        bg, local, delta, no_dc = self._primal(x, d)
        origin, g = d * self.factor, self.grid
        net, gen, flow, lam = self._upstream(origin, delta)
        _, _, _, lam0 = self._upstream(origin, no_dc)
        base = np.zeros((len(x), 35))
        base[:, self.old] = origin[:, None] * g.dist
        base[:, self.tap] -= bg
        base[:, 34] = bg
        load = base.copy()
        load[:, self.b] += x
        lmp = np.empty_like(base)
        lmp0 = np.empty_like(base)
        for arr, upstream, local_gen in ((lmp, lam, local), (lmp0, lam0, np.maximum(0., bg-self.limit))):
            arr[:, self.old] = upstream
            arr[:, np.r_[34, self.b]] = self._local_lmp(upstream[:, self.tap], local_gen)[:, None]
        node_price = np.broadcast_to(r[:, None], lmp.shape).copy()
        if self.mode == "hybrid":
            node_price += lmp - lmp0
        feeder_flow = delta + bg
        line = np.column_stack((flow, feeder_flow, x))
        inj = -net
        inj[:, g.gb] += gen
        angle = np.zeros_like(load)
        angle[:, self.old[1:]] = inj[:, 1:] @ self.upstream.theta_reduced.T
        angle[:, 34] = angle[:, self.tap] - self.x_over_base[0] * feeder_flow
        angle[:, self.b] = angle[:, 34, None] - self.x_over_base[None, 1:] * x
        production = np.column_stack((gen, local))
        net_injection = -load
        net_injection[:, self.gb] += production
        if (np.max(abs(net_injection - line @ self.incidence)) > 1e-6
                or np.max(abs(line - angle @ self.by_angle.T)) > 1e-6
                or np.max(abs(line) - self.limits) > 1e-6
                or np.min(production) < -1e-6 or np.max(gen - g.cap) > 1e-6):
            raise ArithmeticError("Infeasible shared feeder dispatch")
        peak = np.minimum(self.peak_cap, local)
        emergency = np.maximum(0., local-self.peak_cap)
        cost = (gen**2 @ g.cost[:, 0] + gen @ g.cost[:, 1]
                + peak*self.peak_price + emergency*self.emergency_price)
        return dict(price=node_price[:, self.b], node_price=node_price,
                    load=load, base=base, flow=line, gen=production, angle=angle,
                    lmp=lmp, lmp0=lmp0, cost=cost, feeder_import=feeder_flow,
                    feeder_limit=np.full(len(x), self.limit), feeder_bg=bg,
                    peaker=peak, emergency=emergency)


def make_power(cfg, s):
    """Compatibility adapter. No site state or future outcomes are retained."""
    kind = cfg.get("grid", "original")
    if kind in ("original", "fixed", "opf", "hybrid", "flat"):
        u = Power("hybrid" if kind == "original" else kind)
        u.scale = 1
        return u
    if kind in ("scaled", "scaled_fixed"):
        return ReplicaGrid(cfg.get("scale", CFG["replicas"]), fixed=kind.endswith("_fixed"))
    if kind in ("feeder", "feeder_fixed"):
        return SharedFeeder(s, cfg.get("pressure", "tight"), fixed=kind.endswith("_fixed"),
                            background_ratio=cfg.get("background_ratio"))
    raise ValueError("Unknown grid configuration: "+str(kind))
