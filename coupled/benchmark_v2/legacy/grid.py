"""All external bus numbers one-based. Power in MW, R and X in ohms on 33."""

import json
from pathlib import Path

import numpy as np
import osqp
import scipy.sparse as sp
from pypower.case30 import case30

C = json.loads((Path(__file__).resolve().parents[1]/"configs"/"model.json").read_text())


def qp(Q, c, A, l, u, tol=1e-8):
    assert np.all(l <= u + 1e-8)
    l = np.minimum(l, u)
    scale = max(1.0, np.max(abs(c)) / 100)
    Q, c = Q / scale, c / scale
    m = osqp.OSQP()
    m.setup(
        P=sp.csc_matrix(Q),
        q=c,
        A=sp.csc_matrix(A),
        l=l,
        u=u,
        verbose=False,
        eps_rel=tol,
        eps_abs=tol,
        polishing=True,
        max_iter=50000,
    )
    r = m.solve(raise_error=False)
    if not r.info.status.startswith("solved"):
        from types import SimpleNamespace

        import clarabel as cl

        B = sp.vstack([sp.csc_matrix(A), -sp.csc_matrix(A)], format="csc")
        j = np.r_[u, -l]
        B, j = B[np.isfinite(j)], j[np.isfinite(j)]
        settings = cl.DefaultSettings()
        settings.verbose = False
        solver = cl.DefaultSolver(
            sp.triu(sp.csc_matrix(Q), format="csc"), c, B, j, [cl.NonnegativeConeT(len(j))], settings
        )
        out = solver.solve()
        if str(out.status) not in ("Solved", "AlmostSolved"):
            raise ValueError(out.status)
        z = np.zeros(2 * len(l))
        z[np.isfinite(np.r_[u, -l])] = out.z
        return SimpleNamespace(x=np.array(out.x), y=z[: len(l)] - z[len(l) :])
    return r


class Radial:
    def __init__(self, n=4):
        cfg = json.loads((Path(__file__).resolve().parents[1]/"configs"/"ieee33.json").read_text())
        self.cfg = cfg
        self.b = np.array(C["buses33"][:n]) - 1
        self.limits = np.array(cfg["MW"])
        self.lo, self.hi = cfg["vlim"]
        self.dist = np.array(cfg["pct"]) / sum(cfg["pct"])
        r = np.array(cfg["branch"])
        incidence = np.eye(33)[r[:, 2].astype(int) - 1] - np.eye(33)[r[:, 1].astype(int) - 1]
        self.D = np.column_stack((np.zeros(32), np.linalg.inv(incidence[:, 1:].T)))
        self.R, self.X = r[:, 3:5].T / cfg["kV"] ** 2
        self.B = (self.D.T * self.R) @ self.D
        self.Bq = (self.D.T * self.X) @ self.D
        self.H = self.D[:, self.b]
        self.U = self.B[:, self.b]

    def network(self, base, x):
        p = base.copy()
        p[:, self.b] += x
        return p @ self.D.T, 1 - p @ self.B - base @ self.Bq * C["power_factor_tangent"]

    def params(self, base, price, w, m):
        # S = D.T. Reactive flow affects feasibility only, per (28).
        a = price[:, None] + (base @ self.D.T * w) @ self.H + (base @ self.B * m) @ self.U
        g = self.H.T @ (w[:, :, None] * self.H) + self.U.T @ (m[:, :, None] * self.U)
        return a, g

    def nodal(self, base, x, price, w, m):
        p = base.copy()
        p[:, self.b] += x
        return price[:, None] + (p @ self.D.T * w) @ self.D + (p @ self.B * m) @ self.B

    def violation(self, f, v):
        return np.maximum(0, np.abs(f) - self.limits), np.maximum(
            0, np.maximum(v - self.hi, self.lo - v)
        )


class Transmission:
    """PTDF quadratic DC-OPF. Exact KKT active sets batched over time, QP fallback."""

    def __init__(self, native=False):
        d = case30()
        self.b = np.array(C["buses30"]) - 1
        branch = d["branch"]
        self.edges = branch[:, :2].astype(int)
        self.limits = branch[:, 5].copy()
        assert (self.limits > 0).all()
        self.dist = d["bus"][:, 2] / sum(d["bus"][:, 2])
        a = np.eye(30)[self.edges[:, 0] - 1] - np.eye(30)[self.edges[:, 1] - 1]
        b = a / branch[:, 3, None]
        self.ptdf = np.column_stack([np.zeros(len(a)), b[:, 1:] @ np.linalg.inv(a[:, 1:].T @ b[:, 1:])])
        self.gb = d["gen"][:, 0].astype(int) - 1
        self.cost = d["gencost"][:, 4:6].copy()
        self.cap = d["gen"][:, 8].copy()
        if native:
            self.gb = np.r_[self.gb, [6, 10, 18, 27]]
            self.cost = np.vstack((self.cost, np.tile([C["native30"]["renew_c2"], 0], (4, 1))))
            self.cap = np.r_[self.cap, C["native30"]["wind_cap"], C["native30"]["solar_cap"]]
        self.h = self.ptdf[:, self.gb]
        self.scale = C["native30"]["cost_scale"] if native else C["price30_scale"]
        self.cost *= self.scale
        self.cache = {}

    def opf(self, base, x, avail=None, constrained=True):
        p = base.copy()
        p[:, self.b] += x
        h = self.h
        t, n = len(p), len(self.gb)
        D = 1 / (2 * self.cost[:, 0])
        c = self.cost[:, 1]
        g = np.empty((t, n))
        lmp = np.empty_like(p)
        cap = np.broadcast_to(self.cap, g.shape) if avail is None else avail
        shift = p @ self.ptdf.T
        A = np.vstack([np.ones(n), np.eye(n), -np.eye(n), h, -h])
        B = np.column_stack([p.sum(1), cap, np.zeros_like(g), self.limits + shift, self.limits - shift])
        K = np.vstack([np.zeros((1 + 2 * n, 30)), self.ptdf, -self.ptdf])
        K[0] = 1
        end = len(A) if constrained else 1 + 2 * n
        todo = [(np.arange(t), (0,), 0)]
        while todo:
            ix, k, step = todo.pop()
            if step > 20 or len(k) > n:
                for j in ix:
                    r = qp(
                        np.diag(1 / D), c, A[:end], np.r_[B[j, 0], np.full(end - 1, -np.inf)], B[j, :end]
                    )
                    g[j] = r.x
                    lmp[j] = -r.y @ K[:end] * max(1.0, np.max(abs(c)) / 100)
                continue
            if k not in self.cache:
                F = A[list(k)]
                try:
                    inv = np.linalg.inv((F * D) @ F.T)
                except np.linalg.LinAlgError:
                    todo.append((ix, k, 21))
                    continue
                self.cache[k] = F, inv, F @ (D * c)
            F, inv, rhs = self.cache[k]
            y = -(B[ix][:, k] + rhs) @ inv.T
            gen = -(y @ F + c) * D
            errs = gen @ A[:end].T - B[ix, :end]
            if np.max(np.abs(errs[:, k])) > 1e-6:
                todo.append((ix, k, 21))
                continue
            errs[:, 0] = -np.inf
            add = errs.argmax(1)
            add[errs.max(1) < 1e-8] = 0
            if len(k) > 1:
                neg = y[:, 1:].min(1) < -1e-8
                add[neg] = -y[neg, 1:].argmin(1) - 1
            for u in np.unique(add):
                flag = add == u
                if u == 0:
                    g[ix[flag]] = gen[flag]
                    lmp[ix[flag]] = -y[flag] @ K[list(k)]
                else:
                    sub = k + (int(u),) if u > 0 else k[:-u] + k[1 - u :]
                    todo.append((ix[flag], sub, step + 1))
        f = g @ h.T - shift
        assert abs(g.sum(1) - p.sum(1)).max() < 1e-5
        if constrained:
            assert (np.abs(f) - self.limits).max() < 1e-5
        return g, f, lmp
