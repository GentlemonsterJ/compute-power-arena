"""Zhang et al. (37)–(54). Quantities positive for purchases."""

import numpy as np

from .grid import C

U, V = np.triu_indices(4, 1)
E = np.arange(6)
N = C["admm"]


def bounds(x, y, aux):
    mid = (x + y) * 0.5
    return np.where(aux > mid, mid, np.minimum(x, y)), np.where(aux < mid, mid, np.maximum(x, y))


def pair(q):
    return q[:, U, E], q[:, V, E]


def matrix(w):
    t = len(w)
    q = np.zeros((t, 4, 4))
    q[:, U, V] = w
    q[:, V, U] = -w
    return q


def consensus(local, t, params=N, full=False):
    """Local callback receives only its own z-corrected linear coefficient."""
    rho = params["rho"]
    mu = np.zeros((t, 4, 6))
    z = np.zeros_like(mu)
    hist = []
    trace = []
    for k in range(params.get("limit", params.get("max"))):
        intercept = (2 * mu + mu.sum(1, keepdims=True) - z / rho) / 6
        q, x = local(intercept, 1 / (6 * rho))
        nxt = intercept + q / (6 * rho)
        z += rho * (4 * nxt - nxt.sum(1, keepdims=True))
        dual = np.sqrt(((nxt - mu) ** 2).sum(2).max())
        a, b = pair(q)
        primal = np.abs(a + b).max()
        mu = nxt
        hist.append((k + 1, primal, dual, np.max(np.ptp(mu, axis=1))))
        if full:
            trace.append((a.copy(), b.copy(), mu.mean(1), x.copy(), mu.copy()))
        if (
            dual <= params.get("tol", params.get("eps"))
            and primal <= params["qty_tol"]
            and ("limit" not in params or hist[-1][3] <= params["tol"])
        ):
            break
    return dict(
        w=(a - b) / 2,
        p=mu.mean(1),
        x=x,
        hist=np.array(hist),
        trace=trace,
        ok=bool(
            dual <= params.get("tol", params.get("eps"))
            and primal <= params["qty_tol"]
            and ("limit" not in params or hist[-1][3] <= params["tol"])
        ),
    )


def scalar(d, cap, locked, mobile, prices, slope, access, central=False, full=False, params=N):
    """One-hour convex batch adaptation of (47), one variable per incident edge.
    Backlog trades clear first. Shares of local budgets prevent oversale.
    """
    t = len(d)
    spare = np.maximum(0, cap - locked - d)
    excess = np.maximum(0, d + locked - cap)
    sell = np.minimum(params["edge_cap"], spare / 3) * access
    buy = (
        np.minimum(params["edge_cap"], np.where(excess > 0, np.minimum(excess, mobile), mobile) / 3)
        * access
    )
    val = np.where(excess > 0, params["queue_value"], prices * slope)
    reg = params["reg"]
    fee = C["aud_GB"] * params["gb_per_h"]
    upper = np.minimum(buy[:, U], sell[:, V])
    lower = -np.minimum(buy[:, V], sell[:, U])
    diff = val[:, U] - val[:, V]
    opt = ((np.maximum(diff - fee, 0) + np.minimum(diff + fee, 0)) / (2 * reg)).clip(lower, upper)

    def load(w):
        return locked + np.minimum(cap - locked, d - w.sum(2))

    if central:
        # price = supporting marginal cost or willingness to pay of unconstrained side
        seller = np.where(opt >= 0, val[:, V], val[:, U]) + reg * abs(opt)
        buyer = np.where(opt >= 0, val[:, U], val[:, V]) - fee - reg * abs(opt)
        limited = np.where(opt >= 0, sell[:, V] < buy[:, U], sell[:, U] < buy[:, V])
        return dict(
            w=opt,
            p=np.where(limited, buyer, seller),
            x=load(matrix(opt)),
            ok=True,
            hist=np.zeros((1, 4)),
            trace=[],
            gap=0.0,
        )
    q = np.zeros((t, 4, 6))

    def local(intercept, h):
        y = val[:, :, None] - intercept
        vals = ((np.maximum(y - fee, 0) + np.minimum(y, 0)) / (reg + h)).clip(
            -sell[:, :, None], buy[:, :, None]
        )
        q[:, U, E] = vals[:, U, E]
        q[:, V, E] = vals[:, V, E]
        return q, locked + np.minimum(cap - locked, d - q.sum(2))

    r = consensus(local, t, params, full) if full else fast(val, buy, sell, fee, params)
    r["w"] = r["w"].clip(lower, upper)
    r["gap"] = float(abs(r["w"] - opt).max())
    r["x"] = load(matrix(r["w"]))
    return r


def fast(val, buy, sell, fee, params):
    import ctypes as ct
    from pathlib import Path

    global _kernel
    if "_kernel" not in globals():
        _kernel = ct.CDLL(str(Path(__file__).resolve().with_name("admm.so"))).batch
        _kernel.argtypes = (
            [ct.c_int] * 2
            + [ct.c_double] * 5
            + [np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")] * 6
        )
    t = len(val)
    lim = params["limit"]
    h = np.empty((lim, 4))
    w = np.empty((t, 6))
    p = np.empty_like(w)
    n = _kernel(
        t,
        lim,
        params["rho"],
        params["reg"],
        fee,
        params["tol"],
        params["qty_tol"],
        *[np.ascontiguousarray(v, dtype=float) for v in (val, buy, sell)],
        w,
        p,
        h,
    )
    return dict(
        hist=h[:n].copy(),
        w=w,
        p=p,
        trace=[],
        ok=bool(
            h[n - 1, 1] <= params["qty_tol"]
            and h[n - 1, 2] <= params["tol"]
            and h[n - 1, 3] <= params["tol"]
        ),
    )
