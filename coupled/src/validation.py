"""Reproducible numerical diagnostics separate from outcome tables."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linprog

from .case33 import server_domain
from .grid import Radial
from .market import GRID, C
from .market import day as plan_day
from .native import ROOT, NativeLocal
from .ndane import Pairs, central, coordinate, gs, pot, solve
from .p2p import E, U, V
from .workload import scenario


def fixed30():
    # Independent lower LP at the same OPF price, without any bisection boxes.
    data = np.load(ROOT / "p2p/000.npz")
    grid = GRID[30]
    price = data["nodal"][:, grid.b]
    m = NativeLocal(price)
    m.work = data["bw"]
    m.q[:, U, E] = data["left"][-1]
    m.q[:, V, E] = data["right"][-1]
    A, l, u, c = zip(*m.matrices)
    B = sp.block_diag(A).toarray()
    eq = np.zeros((144, 384))
    for i, (_, _, inc) in enumerate(m.models):
        for j, e in enumerate(inc):
            eq[24 * e : 24 * e + 24, 96 * i + 24 * j : 96 * i + 24 * j + 24] = np.eye(24)
    mat, j = np.vstack([B, -B]), np.r_[np.concatenate(u), -np.concatenate(l)]
    r = linprog(
        np.concatenate(c),
        mat[np.isfinite(j)],
        j[np.isfinite(j)],
        eq,
        np.zeros(144),
        bounds=(None, None),
        method="highs",
    )
    assert r.success
    val = sum(
        cost @ np.r_[m.q[:, i, inc].T.ravel(), m.work[:, i]] for i, (_, cost, inc) in enumerate(m.models)
    )
    iw, bw, base, ci, cb = m.data
    const = np.sum((base + ci * iw) * price + C["native30"]["depreciation"] * iw)
    iw_placed = iw - m.q.sum(2)
    machines = (
        iw_placed / (C["native30"]["gamma"] - 1 / C["native30"]["nu"]) + m.work / C["native30"]["gamma"]
    )
    np.savez_compressed(
        ROOT / "dispatch30.npz",
        machines_k=machines,
        iw=iw_placed,
        bw=m.work,
        bw_arrivals=bw,
        iw_arrivals=iw,
        lp=r.x,
        price=price,
    )
    assert abs(val - r.fun) / (const + r.fun) < 0.0001
    return dict(
        admm_cost=float(val + const),
        LP=float(r.fun + const),
        relative_error=float(abs(val - r.fun) / (const + r.fun)),
        iterations=data["hist"][-1].tolist(),
        max_machine_violation=float((machines - C["native30"]["machines_k"]).max()),
    )


def fixed33():
    # Central feasibility certificate, minimum possible worst voltage shortfall.
    g = Radial(3)
    dom = server_domain()
    b = np.array(g.cfg["base_kW"])[:, None] / 1000 * g.dist
    t, n = dom.x0.shape
    price = np.array(g.cfg["price"]) * 1000
    A, l, u = zip(*(dom.constraints(i) for i in range(n)))
    perm = np.arange(n * t).reshape(t, n).T.ravel()
    mat = sp.block_diag(A).toarray()[:, np.argsort(perm)]
    B = np.vstack([mat, -mat])
    j = np.r_[np.concatenate(u), -np.concatenate(l)]
    f, v = g.network(b, np.zeros_like(dom.x0))
    G = np.kron(np.eye(t), g.U)
    A = np.block([[B, np.zeros((len(B), 1))], [G, -np.ones((len(G), 1))]])
    r = linprog(np.r_[np.zeros(t * n), 1.0], A, np.r_[j, (v - g.lo).ravel()], method="highs")
    assert r.success
    checks = []
    for W, M in [(1e-10, 1e-10), (0.1, 0.1), (0.1, 0)]:
        a, G = g.params(b, price, np.full((t, 32), W), np.full((t, 33), M))
        x, h = gs(dom, a, G)
        y = central(dom, a, G)
        phi = lambda z: np.sum(z * (a + coordinate(a * 0, pot(G), z) * 0.5))
        checks.append(
            dict(
                w=W,
                m=M,
                max_abs_mw=float(abs(x - y).max()),
                phi_error=float(abs(phi(x) - phi(y))),
                inner=len(h),
                residual=float(h[-1]),
            )
        )
        np.savez_compressed(ROOT / f"fixed33_{W}_{M}.npz", gs=x, qp=y, steps=h, Gamma=G, alpha=a)
    return dict(min_voltage_shortfall_pu=float(r.fun), cases=checks)


def small():
    g = Radial()
    b = np.zeros((2, 33))
    b[:, 1] = [4.5, 3.0]
    dom = Pairs(np.array([[0.2] * 4, [0.0] * 4]), np.array([[0.2] * 4]))
    out = {}
    for name, opt in [
        ("suggested", {}),
        ("image", dict(original=True)),
        ("large_alpha", dict(params={**C["nd"], "alphaP": 20})),
    ]:
        r = solve(g, b, np.array([1.0, 1.02]), dom, full=True, **opt)
        dh = r["hist"]
        data = {k: v for k, v in r.items() if k != "path"}
        for i, tag in enumerate(["plans", "inner", "weights", "voltage_weights", "linear", "matrices"]):
            vals = [z[i] for z in r["path"]]
            data[tag] = np.concatenate(vals) if i == 1 else np.stack(vals)
        np.savez_compressed(ROOT / f"congestion_{name}.npz", **data)
        out[name] = dict(first=dh[0].tolist(), last=dh[-1].tolist(), converged=r["converged"])
    return out


def trace(d, day, source="main", seed=101, method="S4", share="B75"):
    root = Path(f"results/{source}/{d}/{share}/{seed}/{method}")
    src = np.load(root / "hourly.npz")
    s = scenario(d, seed, share[0], int(share[1:]) / 100)
    dt = slice(day * 24, day * 24 + 24)
    r = plan_day(
        GRID[30],
        method,
        s.prior[dt],
        src["book"][dt],
        s.cap,
        s.idle,
        s.beta,
        src["base_pred"][dt],
        s.forecast_price[dt],
        np.ones(4),
        True,
    )
    assert abs(r["w"] - src["w"][dt]).max() < 1e-6
    for j, path in enumerate(r["trace"]):
        a, b, p, x, mu = zip(*path)
        np.savez_compressed(
            root / f"trace_{day}_{j}.npz",
            left=a,
            right=b,
            p=p,
            busy=x,
            mu=mu,
            residuals=r["ad"][j],
            rate=r["rounds"][j][:, 4:8],
        )


def check_gpu():
    records = []
    for d in ["kestrel", "alibaba"]:
        s = scenario(d, 101, "B", 0.75)
        root = Path(f"results/main/{d}/B75/101")
        nd = np.load(root / "ND" / "hourly.npz")
        for t in range(0, s.T, 24):
            sl = slice(t, t + 24)
            dom = Pairs(nd["x0"][sl], nd["flex"][sl][::2] * s.beta)
            a, g, x = nd["a"][sl], nd["Gamma"][sl], nd["x"][sl]
            y = central(dom, a, g)
            phi = lambda z: (z * (a + coordinate(a * 0, pot(g), z) * 0.5)).sum()
            records.append(
                (
                    d,
                    t // 24,
                    abs(x - y).max(),
                    abs(phi(x) - phi(y)),
                    np.max(abs(coordinate(a, g, x) - nd["lam"][sl])),
                )
            )
        trace(d, 1)
    pd.DataFrame(records, columns=["dataset", "day", "max_gap_MW", "phi_abs", "price_abs"]).to_csv(
        "tables/qp_check.csv", index=False
    )


if __name__ == "__main__":
    out = dict(native30=fixed30(), native33=fixed33(), congestion=small())
    json.dump(out, open(ROOT / "certificates.json", "w"), indent=2)
    print(out)
    check_gpu()
