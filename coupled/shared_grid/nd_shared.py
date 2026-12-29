"""NDANE (Adapted), with a price for shared upstream capacity on intended power.

The local domain is Pairs. The original 32 radial limits and voltage tests stay
inside NDANE. The common firm-capacity confirmation is done by the environment
after the plans reported here; "secure" refers only to the original feeder.
"""
import numpy as np

from src.ndane import P, coordinate, gs, solve


def _root(j, q):
    # Unconstrained minimizer of q z² / 2 - j z, projected onto z >= 0.
    # Break ties toward the earliest minimizer, as in src.ndane.Pairs.
    return np.where(q > 0, j / np.maximum(q, 1e-100), np.where(j > 0, np.inf, 0.0))


def best_response(x0, flex, linear, quad, residual, kappa):
    """One center's exact minimum from aggregate signals only.

    Own powers are A-z and B+z. residual = F - sum(other centers' powers).
    linear includes the background price and nodal cross-term. quad = 2 Γ_ii.
    Each active slot also costs kappa * x * (x - residual). The early
    surcharge vanishes at za; the late one starts at zb. Nonnegative power
    makes each term convex including its kink. The length of the subset with
    negative derivative equals the leftmost minimizer. Integrating this length
    over the three intervals avoids comparing almost-equal objective values.
    """
    A, B = x0[::2], x0[1::2]
    q = quad[::2] + quad[1::2]
    j = linear[::2] - linear[1::2] + quad[::2] * A - quad[1::2] * B
    za, zb = A - residual[::2], residual[1::2] - B
    ka, kb = kappa[::2], kappa[1::2]
    lo = np.minimum(za, zb).clip(0, flex)
    hi = np.maximum(za, zb).clip(0, flex)
    # At infinite F, the corresponding active interval is empty.
    ja = ka * (A + np.where(np.isfinite(za), za, 0.0))
    jb = kb * (np.where(np.isfinite(zb), zb, 0.0) - B)
    both = zb < za
    ra = _root(j + ja, q + 2 * ka)
    rm = _root(j + np.where(both, ja + jb, 0.0), q + 2 * np.where(both, ka + kb, 0.0))
    rb = _root(j + jb, q + 2 * kb)
    z = (ra.clip(0, lo) + (rm.clip(lo, hi) - lo) + (rb.clip(hi, flex) - hi)).clip(0, flex)
    out = np.empty_like(linear, dtype=float)
    out[::2], out[1::2] = A - z, B + z
    return out


def _signals(F, kappa, t):
    F = np.broadcast_to(np.asarray(F, dtype=float), (t,))
    kappa = np.broadcast_to(np.asarray(kappa, dtype=float), (t,))
    if np.isnan(F).any() or np.min(F) < 0 or not np.isfinite(kappa).all() or np.min(kappa) < 0:
        raise ValueError("F must be nonnegative, kappa must be finite and nonnegative")
    return F, kappa


def _inactive(dom, F, kappa):
    upper = dom.x0.sum(axis=1).astype(float)
    upper[1::2] += dom.flex.sum(axis=1)
    return ((F >= upper) | (kappa == 0)).all()


def gs_shared(dom, a, g, F, kappa, params=P):
    """Sequential zero-start best responses to a public network price operator."""
    t, n = a.shape
    F, kappa = _signals(F, kappa, t)
    if _inactive(dom, F, kappa):
        return gs(dom, a, g, params=params)
    x = np.zeros((t, n), dtype=float)
    history = []
    damp = params["damp"]
    variable = dom.flex.max(axis=0) > 0
    for k in range(params["max"]):
        prev = x.copy()
        for i in range(n):
            if not variable[i]:
                x[:, i] = dom.x0[:, i]
                continue
            diag = g[:, i, i]
            # The network publishes the weighted aggregate and residual headroom.
            lin = a[:, i] + (np.einsum("ij,ij->i", g[:, i], x) - diag * x[:, i])
            residual = F - (x.sum(axis=1) - x[:, i])
            best = best_response(dom.x0[:, i], dom.flex[:, i], lin, 2*diag, residual, kappa)
            if k == 0:
                x[:, i] = best
            else:
                x[:, i] += damp * (best - x[:, i])
        diff = np.max(np.abs(x - prev))
        history.append(diff)
        if diff < params["eps"]:
            break
        if k:
            damp = np.clip(
                damp * (0.6 if diff > history[-2] else 1.1), params["damp_min"], params["damp_max"]
            )
    return x, np.array(history)


def solve_nd(grid, base, price, dom, F, kappa):
    """Match src.ndane.solve(mode='ND'), plus shadow and its contribution to lam."""
    t = len(base)
    F, kappa = _signals(F, kappa, t)
    if _inactive(dom, F, kappa):
        return dict(**solve(grid, base, price, dom), shadow=np.zeros(t))
    w = np.full((t, len(grid.limits)), float(P["W"]))
    m = np.full((t, base.shape[1]), float(P["M"]))
    hist = []
    for step in range(P["outer_max"]):
        a, g = grid.params(base, price, w, m)
        x, inn = gs_shared(dom, a, g, F, kappa)
        f, v = grid.network(base, x)
        df, dv = grid.violation(f, v)
        secure = max(df.max(), dv.max()) < P["outer_eps"]
        hist.append([step + 1, len(inn), inn[-1], df.max(), dv.max(), w.max(), m.max()])
        if secure or step + 1 >= P["outer_max"]:
            break
        w = w * (1 + P["alphaP"] * df / grid.limits)
        m = m * (1 + P["alphaV"] * dv / (grid.hi - grid.lo))
        if not np.isfinite(w).all() or not np.isfinite(m).all():
            raise FloatingPointError("NDANE network penalties overflowed")
    shadow = kappa * np.maximum(x.sum(axis=1) - F, 0.0)
    return dict(
        x=x, w=w, m=m, a=a, g=g, f=f, v=v, lam=coordinate(a, g, x) + shadow[:, None],
        hist=np.asarray(hist), path=[], shadow=shadow, secure=bool(secure),
        converged=bool(secure and inn[-1] < P["eps"]),
    )
