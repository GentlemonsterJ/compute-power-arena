"""Nested distributed adaptive Nash equilibrium.  x[hour, center]."""

from dataclasses import dataclass

import numpy as np

from .grid import C, qp

P = C["nd"]


def coordinate(a, g, x):
    return a + (g @ x[:, :, None]).squeeze(-1)


def pot(g):
    return g + np.eye(g.shape[1]) * g


@dataclass
class Pairs:
    """Feasible continuous shift in disjoint two-hour blocks. Energy conserved."""

    x0: np.ndarray
    flex: np.ndarray

    def response(self, i, linear, quad):
        a = self.x0[::2, i]
        b = self.x0[1::2, i]
        q = quad[::2] + quad[1::2]
        j = linear[::2] - linear[1::2] + quad[::2] * a - quad[1::2] * b
        z = np.where(q > 0, j / np.maximum(q, 1e-100), np.where(j > 0, np.inf, 0)).clip(
            0, self.flex[:, i]
        )
        r = np.empty_like(linear)
        r[::2] = a - z
        r[1::2] = b + z
        return r

    def constraints(self, i):
        a = self.x0[:, i]
        f = self.flex[:, i]
        E = np.repeat(np.eye(len(f)), 2, axis=1)
        return (
            np.vstack([np.eye(len(a)), E]),
            np.r_[a - np.column_stack([f, 0 * f]).ravel(), E @ a],
            np.r_[a + np.column_stack([0 * f, f]).ravel(), E @ a],
        )


@dataclass
class Cumulative:
    """Server approximation. Executed energy bounded by release and due envelopes."""

    x0: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    due: np.ndarray
    release: np.ndarray

    def constraints(self, i):
        t = len(self.x0)
        return (
            np.vstack([np.eye(t), np.tri(t)]),
            np.r_[self.lower[:, i], self.due[:, i]],
            np.r_[self.upper[:, i], self.release[:, i]],
        )

    def response(self, i, linear, quad):
        # linear part constant per two-hour block may be eliminated for pairs only
        from scipy.optimize import linprog

        A, l, u = self.constraints(i)
        if np.max(quad) < 1e-7:
            # evaluate a vertex, certify exact convex optimality via a gradient LP
            def lp(c):
                r = linprog(
                    c,
                    np.vstack([A, -A]),
                    np.r_[u, -l],
                    bounds=(None, None),
                    method="highs",
                    options={"dual_feasibility_tolerance": 1e-10},
                )
                if not r.success:
                    raise ValueError(r.message)
                return r.x

            v = lp(linear)
            grad = linear + quad * v
            if grad @ (v - lp(grad)) < 1e-10:
                return v
        return qp(np.diag(quad), linear, A, l, u, 1e-8).x


def central(dom, a, g, social=False):
    """Independent full QP via OSQP, no shared GS code."""
    t, n = a.shape
    import scipy.sparse as sp

    Q = 2 * g if social else pot(g)
    A, L, U = zip(*(dom.constraints(i) for i in range(n)))
    perm = np.arange(n * t).reshape(t, n).T.ravel()
    mat = sp.block_diag(A, format="csc")[:, np.argsort(perm)]
    return qp(
        sp.block_diag(list(Q), format="csc"), a.ravel(), mat, np.concatenate(L), np.concatenate(U)
    ).x.reshape(t, n)


def gs(dom, a, g, start=None, params=P, social=False):
    # For the social-cost comparator only, use the gradient of sum_i J_i.
    x = np.zeros_like(a) if start is None else start.copy()
    history = []
    n = a.shape[1]
    damp = params["damp"]
    for k in range(params["max"]):
        prev = x.copy()
        for i in range(n):
            diag = g[:, i, i]
            cross = np.einsum("ij,ij->i", g[:, i], x) - diag * x[:, i]
            best = dom.response(i, a[:, i] + cross * (2 if social else 1), 2 * diag)
            if k == 0:
                x[:, i] = best
            else:
                x[:, i] += damp * (best - x[:, i])
        diff = np.max(abs(x - prev))
        history.append(diff)
        if diff < params["eps"]:
            break
        if k:
            damp = np.clip(
                damp * (0.6 if diff > history[-2] else 1.1), params["damp_min"], params["damp_max"]
            )
    return x, np.array(history)


def taking(dom, price):
    return np.column_stack(
        [dom.response(i, price[:, i], np.zeros(len(price))) for i in range(price.shape[1])]
    )


def solve(grid, base, price, dom, mode="ND", params=P, original=False, full=False):
    t, n = dom.x0.shape
    w = np.full((t, 32), float(params["W"]))
    m = np.full((t, 33), float(params["M"]))
    if mode == "Unaware":
        w[:, 1:] = 0
        m[:] = 0
    hist = []
    path = []
    x = None
    for step in range(params["outer_max"]):
        a, g = grid.params(base, price, w, m)
        if mode == "Fixed":
            x, inn = dom.x0.copy(), np.array([0.0])
        elif mode == "Taking":
            x, inn = taking(dom, np.tile(price[:, None], (1, n))), np.array([0.0])
        elif mode == "Social":
            x, inn = central(dom, a, g, True), np.array([0.0])
        else:
            x, inn = gs(dom, a, g, x if original else None, params)
        f, v = grid.network(base, x)
        df, dv = grid.violation(f, v)
        secure = max(df.max(), dv.max()) < params["outer_eps"]
        hist.append([step + 1, len(inn), inn[-1], df.max(), dv.max(), w.max(), m.max()])
        if full:
            path.append((x.copy(), inn, w.copy(), m.copy(), a, g))
        if secure or mode not in ("ND", "Social") or step + 1 >= params["outer_max"]:
            break
        if original:
            df, dv = df.max(0), dv.max(0)
        w = w * (1 + params["alphaP"] * df / grid.limits)
        m = m * (1 + params["alphaV"] * dv / (grid.hi - grid.lo))
        if not np.all(np.isfinite(w)) or not np.all(np.isfinite(m)):
            raise FloatingPointError
    return dict(
        x=x,
        w=w,
        m=m,
        a=a,
        g=g,
        f=f,
        v=v,
        lam=coordinate(a, g, x),
        hist=np.array(hist),
        path=path,
        secure=bool(secure),
        converged=bool(inn[-1] < params["eps"] and (secure or mode not in ("ND", "Social"))),
    )


def local_feedback(grid, base, price, dom, params):
    """No trade bridge for the P2P price-taking lower response on the same radial network."""
    from .p2p import bounds

    t = len(base)
    w = np.full((t, 32), params["W"])
    m = np.full((t, 33), params["M"])
    a, g = grid.params(base, price, w, m)
    x = dom.x0.copy()
    old = None
    lo = dom.x0[::2] - dom.flex
    hi = dom.x0[::2].copy()
    hist = []

    def response(plan):
        raw = taking(dom, coordinate(a, g, plan))
        raw[::2] = raw[::2].clip(lo, hi)
        raw[1::2] = dom.x0[::2] + dom.x0[1::2] - raw[::2]
        return raw

    for k in range(C["admm"]["outer_max"]):
        nxt = response(x)
        err = abs(nxt - x).max()
        f, v = grid.network(base, nxt)
        df, dv = grid.violation(f, v)
        hist.append([k + 1, 1, err, df.max(), dv.max(), w.max(), m.max()])
        if err < params["eps"]:
            break
        if old is not None and abs(nxt - old).max() < params["eps"]:
            aux = response((x + nxt) / 2)
            lo, hi = bounds(x[::2], nxt[::2], aux[::2])
        old, x = x, nxt
    return dict(
        x=nxt,
        w=w,
        m=m,
        a=a,
        g=g,
        f=f,
        v=v,
        lam=coordinate(a, g, nxt),
        hist=np.array(hist),
        path=[],
        converged=bool(err < params["eps"]),
    )
