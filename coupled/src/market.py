"""Plan using predicted demand only. Post-delivery settlement uses a separate replay."""

import time
from pathlib import Path

import numpy as np
import pandas as pd

from .grid import C, Radial, Transmission
from .ndane import Pairs, solve, taking
from .p2p import N, bounds, matrix, scalar
from .workload import Dispatch, divide, forecast

M30 = ["S1", "S2", "S3", "S4", "Central30"]
M33 = ["Fixed", "Taking", "Unaware", "ND", "Social"]
GRID = {30: Transmission(), 33: Radial()}


def shift(arr, delay):
    new = arr.copy()
    new[::2] -= delay
    new[1::2] += delay
    return new


def bilateral(kind, dom, d, mobile, book, cap, idle, beta, price, grid, base, access, detail):
    feedback = kind in ("S3", "S4", "Central30")
    trade = kind in ("S2", "S4", "Central30")
    orig = dom.x0.copy()
    x = orig.copy()
    lam0 = grid.opf(base, orig * 0)[2] if feedback else None
    log = []
    ad = []
    trace = []
    last = None
    oldz = None
    low = np.zeros_like(dom.flex)
    high = dom.flex / beta
    cycle = False
    outer_history = []
    cuts = []

    def schedule(price):
        loc = taking(dom, price)
        return ((orig - loc) / beta)[::2].clip(low, high)

    for step in range(N["outer_max"]):
        rate = np.tile(price[:, None], (1, 4))
        if feedback:
            rate += (grid.opf(base, x)[2] - lam0)[:, grid.b]
        z = schedule(rate)
        local = shift(orig, z * beta)
        req = shift(d, z)
        mob = np.minimum(req, mobile)
        if trade:
            r = scalar(req, cap, book, mob, rate, beta, access, kind == "Central30", full=detail)
            new = idle + beta * r["x"]
            if detail:
                trace.append(r["trace"])
            ad.append(r["hist"])
        else:
            new = local
            r = dict(w=np.zeros((24, 6)), p=np.zeros((24, 6)), ok=True, gap=0.0, hist=np.zeros((1, 4)))
        outer_history.append(np.column_stack([x, rate, new, r["w"], r["p"]]))
        err = np.max(abs(new - x))
        log.append([step + 1, err, len(r["hist"]), *r["hist"][-1, 1:], int(r["ok"]), r["gap"]])
        if not feedback or err <= N["outer_tol_MW"]:
            break
        if last is not None and np.max(abs(last - new)) <= N["outer_tol_MW"]:
            # (51)-(54) on each feasible temporal degree of freedom.
            # Apply before exchange, never force net transfers through a projection.
            cycle = True
            mid = (new + x) / 2
            auxprice = price[:, None] + (grid.opf(base, mid)[2] - lam0)[:, grid.b]
            aux = schedule(auxprice)
            low, high = bounds(z, oldz, aux)
            cuts.append(np.stack([z, oldz, aux, low, high]))
            last = None
            x = new
        else:
            last, x = x, new
        oldz = z
    delay = np.zeros_like(orig)
    delay[::2] = z
    return dict(
        x=new,
        lam=rate,
        delay=delay,
        w=r["w"],
        p=r["p"],
        iterations=np.array(log),
        ad=ad,
        trace=trace,
        cycle=cycle,
        rounds=outer_history,
        cuts=cuts,
        ok=bool(all(v[6] for v in log) and (not feedback or err <= N["outer_tol_MW"])),
    )


def day(grid, kind, past, book, cap, idle, beta, base, price, access, detail=False, params=None):
    d, mobile, busy, z = forecast(past, cap, book)
    dom = Pairs(idle + (book + busy) * beta, z * beta)
    common = dict(book=book, requests=d, mobile=mobile, flex=np.repeat(z, 2, axis=0), x0=dom.x0)
    if isinstance(grid, Transmission):
        r = bilateral(kind, dom, d, mobile, book, cap, idle, beta, price, grid, base, access, detail)
        gen, f, nodal = grid.opf(base, r["x"])
        if kind in ("S1", "S2"):
            nodal = np.tile(price[:, None], (1, 30))
        else:
            nodal = price[:, None] + nodal - grid.opf(base, 0 * dom.x0)[2]
        return dict(**common, **r, f=f, gen=gen, nodal=nodal)
    from .ndane import local_feedback

    res = (
        local_feedback(grid, base, price, dom, params or C["nd"])
        if kind == "Local30on33"
        else solve(grid, base, price, dom, mode=kind, params=params or C["nd"], full=detail)
    )
    x = res["x"]
    w, m = res["w"], res["m"]
    delay = np.zeros_like(x)
    delay[::2] = np.maximum(0, (dom.x0 - x)[::2] / beta)
    return dict(
        **common,
        x=x,
        lam=res["lam"],
        nodal=grid.nodal(base, x, price, w, m),
        delay=delay,
        w=np.zeros((24, 6)),
        p=np.zeros((24, 6)),
        iterations=res["hist"],
        W=w,
        M=m,
        Gamma=res["g"],
        a=res["a"],
        f=res["f"],
        v=res["v"],
        ad=[],
        ok=res["converged"],
        cycle=False,
        trace=res["path"],
    )


def metrics(s, kind, grid, q, log, busy, base, arrays, seconds, scale):
    b = s.owner
    e = log.executor.to_numpy() - 1

    def add(arr, k=b):
        return np.bincount(k, np.asarray(arr), minlength=4)

    x = arrays["actual"]
    f = arrays.get("pre_dispatch_flow", arrays["f"])
    flow = arrays["actual_flow"]
    rates = arrays["actual_rate"]
    # Scale represents identical parallel replicas; money and delivered hours per copy.
    fee = (rates * x).sum(0) / scale
    mig = e != b
    work = log.worked.to_numpy() * mig
    buys = add(log.amount)
    sells = add(log.amount, e)
    assert abs(buys.sum() - sells.sum()) < 1e-6
    profit = add(log.revenue) - add(log.fine) - add(log.external) - fee + sells - buys
    energy = x.sum(0) / scale
    assert np.allclose(energy, s.idle * s.T + busy.sum(0) * s.beta)
    center = pd.DataFrame(
        dict(
            dc=np.arange(1, 5),
            gpu=s.cap,
            jobs=add(np.ones(s.n)).astype(int),
            customer=add(log.revenue),
            fines=add(log.fine),
            transfer=add(log.external),
            electricity=fee,
            sold=sells,
            purchased=buys,
            sell_h=add(work, e),
            buy_h=add(work),
            profit=profit,
            energy=energy,
            utilization=100 * busy.mean(0) / s.cap,
            sla=100 * divide(add(~log.on_time), add(np.ones(s.n))),
            planned_buy=np.maximum(0, matrix(arrays["w"])).sum((0, 2)),
            planned_sell=np.maximum(0, -matrix(arrays["w"])).sum((0, 2)),
        )
    )
    ref = log.delivered.sum()
    planned = abs(arrays["w"]).sum()
    allocated = arrays["assigned"].sum()
    assert allocated <= planned + 1e-5
    violation = np.maximum(0, abs(f) - grid.limits)
    total = base.sum(1) + x.sum(1)
    diag = dict(
        method=kind,
        grid=len(grid.dist),
        dataset=s.dataset,
        seed=s.seed,
        shares=s.shares,
        target=s.target,
        active=s.active,
        scale=scale,
        jobs=len(log),
        completed=log.completed.sum(),
        unfinished=(~log.completed).sum(),
        capacity=s.cap.sum(),
        T=s.T,
        profit=profit.mean(),
        cost=float(divide(fee.sum() + log.external.sum(), ref)),
        coverage=100 * ref / s.runtime.sum(),
        peak=total.max(),
        dc_peak=x.sum(1).max(),
        plan_over=100 * (violation > 1e-8).mean(),
        actual_over=100 * ((abs(flow) - grid.limits) > 1e-8).mean(),
        max_loading=100 * (abs(flow) / grid.limits).max(),
        plan_max=100 * (abs(f) / grid.limits).max(),
        over_mwh=violation.sum(),
        opf_over=100 * ((abs(arrays["f"]) - grid.limits) > 1e-8).mean(),
        forced_h=0,
        busy=busy.sum(),
        power_mae=abs(x - arrays["x"]).mean(),
        delivered=ref,
        reference=s.runtime.sum(),
        utilization=100 * busy.sum() / s.cap.sum() / s.T,
        sla=100 * (~log.on_time).mean(),
        electricity=fee.sum(),
        energy=energy.sum(),
        planned=planned,
        allocated=allocated,
        unassigned=planned - allocated,
        traded=work.sum(),
        plan_error=work.sum() - planned,
        migrated=mig.sum(),
        migration=100 * mig.mean(),
        external=log.external.sum(),
        delay=log.delay.sum(),
        deferred=log.deferral.sum(),
        price_std=rates.std(),
        price_effect=np.max(abs(rates - s.rrp[:, None])),
        runtime=seconds,
        days=len(q),
        failed_days=sum(not item["ok"] for item in q),
        cycles=sum(int(item["cycle"]) for item in q),
        outer=sum(len(item["iterations"]) for item in q),
        inner=sum(np.sum(item["iterations"][:, 2 if len(grid.dist) == 30 else 1]) for item in q),
        gap_max=max(max(item["iterations"][:, -1]) for item in q) if len(grid.dist) == 30 else 0.0,
        **{f"profit_{i + 1}": profit[i] for i in range(4)},
    )
    if "v" in arrays:
        diag.update(
            vmin=arrays["v"].min(),
            actual_vmin=arrays["actual_voltage"].min(),
            max_W=arrays["W"].max(),
            max_M=arrays["M"].max(),
            off_diagonal=(arrays["Gamma"] * (1 - np.eye(4))).max(),
        )
    return diag, center


def run(s, kind, root=None, access=None, scale=1, detail=False, params=None):
    tick = time.perf_counter()
    access = np.ones(4) if access is None else np.asarray(access)
    n = 30 if kind in M30 else 33
    grid = GRID[n]
    factor = C[f"base{n}_MW_at_10000"] / 10000
    base = s.demand[:, None] * factor * grid.dist
    pred = s.forecast_base[:, None] * factor * grid.dist
    engine = Dispatch(s)
    q = []
    for t in range(0, s.T, 24):
        sl = slice(t, t + 24)
        r = day(
            grid,
            kind,
            s.prior[sl],
            engine.booked(t),
            s.cap,
            s.idle * scale,
            s.beta * scale,
            pred[sl],
            s.forecast_price[sl],
            access,
            detail,
            params,
        )
        assert np.max(r["x"] - scale * (s.idle + s.beta * s.cap)) < 1e-7
        engine.allocate(t, r)
        q.append(r)
    busy, log = engine.ledger()
    skip = ("iterations", "ok", "ad", "trace", "cycle", "rounds", "cuts")
    arrays = {k: np.concatenate([r[k] for r in q]) for k in q[0] if k not in skip}
    x = (s.idle + busy * s.beta) * scale
    arrays.update(actual=x, busy=busy, assigned=engine.estimated, base=base, base_pred=pred)
    if n == 30:
        gen, flow, prices = grid.opf(base, x)
        plan_ed = grid.opf(pred, arrays["x"], constrained=False)
        arrays.update(pre_dispatch_flow=plan_ed[1], actual_gen=gen)
        if kind in ("S1", "S2"):
            nodal = np.tile(s.rrp[:, None], (1, n))
        else:
            nodal = s.rrp[:, None] + prices - grid.opf(base, x * 0)[2]
    else:
        flow, v = grid.network(base, x)
        # Same external pricing rule. Unaware agents optimize against a reduced model only.
        w = (
            arrays["W"]
            if kind in ("ND", "Social")
            else np.full_like(arrays["W"], (params or C["nd"])["W"])
        )
        m = (
            arrays["M"]
            if kind in ("ND", "Social")
            else np.full_like(arrays["M"], (params or C["nd"])["M"])
        )
        nodal = grid.nodal(base, x, s.rrp, w, m)
        arrays.update(actual_voltage=v)
    arrays.update(actual_nodal=nodal, actual_flow=flow, actual_rate=nodal[:, grid.b])
    diag, centers = metrics(s, kind, grid, q, log, busy, base, arrays, time.perf_counter() - tick, scale)
    if root is not None:
        root = Path(root)
        root.mkdir(exist_ok=True, parents=True)
        log.to_parquet(root / "jobs.parquet", compression="zstd", index=False)
        centers.to_csv(root / "centers.csv", index=False)
        it = np.vstack(
            [
                np.column_stack([np.full(len(r["iterations"]), i), r["iterations"]])
                for i, r in enumerate(q)
            ]
        )
        arrays.update(iterations=it, converged=np.array([r["ok"] for r in q]))
        ad = [
            np.column_stack([np.full(len(h), i), np.full(len(h), j), h])
            for i, r in enumerate(q)
            for j, h in enumerate(r["ad"])
        ]
        if n == 30:
            arrays["rounds"] = np.concatenate([np.stack(r["rounds"]) for r in q])
            for i, r in enumerate(q):
                if r["cuts"]:
                    arrays["cuts_" + str(i)] = np.stack(r["cuts"])
        if ad:
            arrays.update(residuals=np.vstack(ad))
        np.savez_compressed(root / "hourly.npz", **arrays)
        pd.DataFrame([diag]).to_csv(root / "summary.csv", index=False)
    return diag, centers, log, arrays, q
