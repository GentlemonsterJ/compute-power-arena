"""24 h mechanism checks. Reconstructed profiles, not the authors' outcome data."""

import json
from pathlib import Path

import numpy as np
import osqp
import scipy.sparse as sp
from scipy.optimize import linprog

from .grid import C, Transmission
from .p2p import U, V, bounds, consensus, matrix

P = C["native30"]
ROOT = Path("results/native")
ROOT.mkdir(exist_ok=True, parents=True)


def profiles(fixture=False):
    h = np.arange(24)
    raw = json.load(open("configs/native30_profiles.json"))
    iw, bw, due = [np.array(raw[name]) for name in ("iw_k", "bw_k", "due_k")]
    if fixture:
        iw[:] = C["check30"]["iw"]
        bw[:] = due[:] = 0
        bw[0] = due[3] = C["check30"]["batch"]
    out = P["outdoor_mean_C"] + P["outdoor_swing_C"] * np.sin((h - P["outdoor_phase"]) * np.pi / 12)
    cop = np.array(P["cop"])
    base = (
        P["aux_mw"]
        + (P["aux_mw"] + P["thermal"] * (out[:, None] - P["indoor_C"])) / cop
        + P["cool_floor"]
    )
    g = P["gamma"]

    def slope(speed):
        return ((P["idle_kw"] + P["network_kw"]) / speed + (P["peak_kw"] - P["idle_kw"]) / g) * (
            1 + 1 / cop
        )

    return iw, bw, due, base, slope(g - 1 / P["nu"]), slope(g)


class NativeLocal:
    """w_ij and executed BW. Remaining linear equalities eliminated algebraically."""

    def __init__(self, prices, box=None, trade=True, reg=0.0, fixture=False):
        self.reg = reg
        iw, bw, due, base, ci, cb = profiles(fixture)
        self.data = iw, bw, base, ci, cb
        self.models = []
        self.q = np.zeros((24, 4, 6))
        self.work = np.zeros((24, 4))
        self.matrices = []
        self.trade = trade
        for i in range(4):
            inc = np.where((U == i) | (V == i))[0]
            I = np.eye(24)
            B = np.hstack([I * 0, I * 0, I * 0, I])
            S = np.hstack([I, I, I, I * 0])
            speed = P["gamma"] - 1 / P["nu"]
            link = P["link"] if trade else 0
            mw0 = base[:, i] + ci[i] * iw[:, i]
            A = np.vstack(
                [np.eye(96), S, -S / speed + B / P["gamma"], np.tri(24) @ B, -ci[i] * S + cb[i] * B]
            )
            l = np.r_[
                np.full(72, -link),
                np.zeros(24),
                np.full(48, -np.inf),
                due[:, i].cumsum(),
                (box[0][:, i] if box else 0) - mw0,
            ]
            u = np.r_[
                np.full(72, link),
                np.full(24, np.inf),
                iw[:, i],
                P["machines_k"][i] - iw[:, i] / speed,
                bw[:, i].cumsum(),
                (box[1][:, i] if box else P["grid_max_MW"][i]) - mw0,
            ]
            c = (cb[i] * B - ci[i] * S).T @ prices[:, i] + P["depreciation"] * (B - S).sum(0)
            m = osqp.OSQP()
            m.setup(
                P=sp.diags(
                    np.r_[np.full(72, 1 / (6 * P["rho"])), np.zeros(24)] + self.reg, format="csc"
                ),
                q=c,
                A=sp.csc_matrix(A),
                l=l,
                u=u,
                verbose=False,
                eps_abs=1e-6,
                eps_rel=1e-8,
                max_iter=1200,
                check_termination=10,
            )
            self.models.append((m, c, inc))
            self.matrices.append((A, l, u, c))

    def __call__(self, z, h):
        iw, bw, base, ci, cb = self.data
        for i, (m, c, inc) in enumerate(self.models):
            q = c.copy()
            q[:72] += z[:, i, inc].T.ravel()
            m.update(q=q)
            r = m.solve(raise_error=False)
            if not r.info.status.startswith("solved"):
                import clarabel as cl

                A, l, u, c = self.matrices[i]
                B, j = np.vstack([A, -A]), np.r_[u, -l]
                B, j = B[np.isfinite(j)], j[np.isfinite(j)]
                settings = cl.DefaultSettings()
                settings.verbose = False
                solver = cl.DefaultSolver(
                    sp.diags(np.r_[np.full(72, h), np.zeros(24)] + self.reg, format="csc"),
                    q,
                    sp.csc_matrix(B),
                    j,
                    [cl.NonnegativeConeT(len(j))],
                    settings,
                )
                r = solver.solve()
                if str(r.status) not in ("Solved", "AlmostSolved"):
                    raise ValueError(r.status)
                from types import SimpleNamespace

                r = SimpleNamespace(x=np.array(r.x))
            self.q[:, i, inc] = r.x[:72].reshape(3, 24).T
            self.work[:, i] = r.x[72:]
        return self.q, base + ci * (iw - self.q.sum(2)) + cb * self.work

    def certificate(self):
        A, l, u, c = zip(*self.matrices)
        B = sp.block_diag(A).toarray()
        eq = np.zeros((144, 384))
        for i, (_, _, inc) in enumerate(self.models):
            for j, e in enumerate(inc):
                eq[24 * e : 24 * e + 24, 96 * i + 24 * j : 96 * i + 24 * j + 24] = np.eye(24)
        mat, j = np.vstack([B, -B]), np.r_[np.concatenate(u), -np.concatenate(l)]
        r = linprog(
            np.concatenate(c),
            mat[np.isfinite(j)],
            j[np.isfinite(j)] + 2e-5,
            eq,
            np.zeros(144),
            bounds=(None, None),
            method="highs",
        )
        if self.reg:
            from .grid import qp

            B = np.vstack([B, eq])
            sol = qp(
                np.eye(B.shape[1]) * self.reg,
                np.concatenate(c),
                B,
                np.r_[np.concatenate(l), np.zeros(144)],
                np.r_[np.concatenate(u), np.zeros(144)],
            )
            vals = np.concatenate(
                [
                    np.r_[self.q[:, i, inc].T.ravel(), self.work[:, i]]
                    for i, (_, _, inc) in enumerate(self.models)
                ]
            )
            fun = lambda y: np.concatenate(c) @ y + self.reg * 0.5 * (y @ y)
            return float(fun(vals) - fun(sol.x))
        if not r.success:
            return None
        val = sum(
            cost @ np.r_[self.q[:, i, inc].T.ravel(), self.work[:, i]]
            for i, (_, cost, inc) in enumerate(self.models)
        )
        return float(val - r.fun)


def native30(trade=True, tag="p2p", reg=0.0, fixture=False):
    grid = Transmission(True)
    iw, bw, due, base, ci, cb = profiles(fixture)
    h = np.arange(24)
    supply = np.tile(grid.cap, (24, 1))
    supply[:, 6:8] *= P["wind_cf"] + P["wind_amplitude"] * np.cos(h[:, None] * np.pi / 12)
    supply[:, 8:] *= np.maximum(0, np.sin((h[:, None] - 6) * np.pi / 12))
    load = (P["base_MW"] + P["swing_MW"] * np.sin((h[:, None] - P["phase"]) * np.pi / 12)) * grid.dist

    def price(x):
        return grid.opf(load, x, supply)

    x = base + ci * iw + cb * bw
    last = None
    box = None
    history = []
    root = ROOT / tag
    root.mkdir(exist_ok=True)
    status = "limit"
    for it in range(P["outer_max"]):
        gen, flow, lmp = price(x)
        local = NativeLocal(lmp[:, grid.b], box, trade, reg, fixture)
        r = consensus(local, 24, {**P, "max": P["guard_max"]} if tag == "guarded" else P, True)
        new = r["x"]
        err = abs(new - x).max()
        cycle = last is not None and abs(new - last).max() <= P["power_tol"] and err > P["power_tol"]
        history.append([it + 1, err, int(cycle), len(r["hist"]), *r["hist"][-1, 1:]])
        trace = list(zip(*r["trace"]))
        np.savez_compressed(
            root / f"{it:03d}.npz",
            g=gen,
            f=flow,
            nodal=lmp,
            x0=x,
            x=new,
            bw=local.work,
            w=r["w"],
            p=r["p"],
            hist=r["hist"],
            left=trace[0],
            right=trace[1],
            price_iter=trace[2],
            power_iter=trace[3],
            mu=trace[4],
        )
        if not r["ok"]:
            status = "inner_limit"
            break
        if err <= P["power_tol"]:
            status = "converged"
            break
        if cycle:
            mid = (new + x) / 2
            aux = consensus(
                NativeLocal(price(mid)[2][:, grid.b], box, trade, reg, fixture), 24, P, False
            )
            box = bounds(x, new, aux["x"])
            if tag == "tolerance":
                # Sensitivity: allow one outer stopping tolerance of slack on the bound facing the midpoint.
                lo, hi = box
                pad = P["power_tol"]
                box = (
                    np.maximum(np.minimum(new, x), lo - pad),
                    np.minimum(np.maximum(new, x), hi + pad),
                )
            if tag == "guarded":
                box = (
                    np.maximum(box[0] - P["guard_MW"], 0),
                    np.minimum(box[1] + P["guard_MW"], P["grid_max_MW"]),
                )
            np.savez_compressed(
                root / f"aux{it}.npz", mid=mid, aux=aux["x"], lo=box[0], hi=box[1], hist=aux["hist"]
            )
        last, x = x, new
    p = r["p"]
    revenue = P["revenue"] * (iw + bw)
    executed = iw - matrix(r["w"]).sum(2) + local.work
    profit = (
        revenue - P["depreciation"] * executed - lmp[:, grid.b] * new - matrix(p * r["w"]).sum(2)
    ).sum(0)
    obj = dict(
        reg=reg,
        status=status,
        history=history,
        profit=profit.tolist(),
        energy=float(new.sum()),
        volume=float(abs(r["w"]).sum()),
        lp_gap=local.certificate(),
        max_flow_ratio=float((abs(flow) / grid.limits).max()),
    )
    json.dump(obj, open(root / "summary.json", "w"), indent=2)
    print(tag, status, history[-1], profit, obj["lp_gap"], flush=True)


if __name__ == "__main__":
    native30(True, "smoke", fixture=True)
    native30(False, "local")
    native30()
    native30(True, "guarded")
    native30(True, "regularized", P["regularization"])
    native30(True, "tolerance")
