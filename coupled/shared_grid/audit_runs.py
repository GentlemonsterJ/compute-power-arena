"""Independent event, contract and grid reconstruction from saved B75 runs.

Run from coupled/. No simulator, market solver, or historical run outputs are
imported. Only shared_grid/results/audit.csv is written. Numerical tolerances are
absolute in physical units, with a small relative term for financial totals.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "inputs"
OUT = ROOT / "results"
MODEL = json.loads((ROOT.parent / "configs/model.json").read_text())
GRID = json.loads((ROOT.parent / "configs/ieee33.json").read_text())
CFG = json.loads((ROOT / "config.json").read_text())
EPS = CFG["tol_mw"]
CUT = {ds: days * 24 for ds, days in CFG["calibration_days"].items()}


def require(condition, label):
    if not np.all(condition):
        raise ValueError(label)


def check(actual, expected, label, atol=EPS):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=1e-10,
                               equal_nan=True, err_msg=label)


def pct(count, total):
    a, b = np.broadcast_arrays(np.asarray(count), np.asarray(total))
    return np.divide(a * 100., b, out=np.full(a.shape, np.nan), where=b != 0)


@lru_cache(maxsize=12)
def source(dataset, seed):
    j = pd.read_parquet(DATA / f"{dataset}_{seed}.parquet", use_threads=False)
    require(j.gpu_count == 1, "single-GPU contract")
    rng = np.random.default_rng(seed + MODEL["owner_seed_offset"])
    probs = np.cumsum(np.asarray(CFG["ownership"]) * 100)
    j["owner"] = np.searchsorted(probs, rng.random(len(j)) * 100) + 1
    j["mobile"] = rng.random(len(j)) < MODEL["migration_fraction"]
    j["transfer_GB"] = rng.uniform(*MODEL["data_GB"], len(j))
    for attr in ("arrival_time", "due_time", "deadline"):
        j[attr] = (j[attr] + MODEL[dataset]["offset_s"]) / 3600
    return j


@lru_cache(maxsize=1)
def prices():
    return pd.read_csv(DATA / "aemo.csv")


@lru_cache(maxsize=1)
def capacities_locked():
    path = OUT / "calibration.csv"
    lock = (OUT / "calibration.sha256").read_text().split()[0]
    require(hashlib.sha256(path.read_bytes()).hexdigest() == lock, "calibration hash")
    rows = pd.read_csv(path, float_precision="round_trip")
    for ds, frame in rows.groupby("dataset"):
        ref = pd.read_csv(OUT / f"{ds}_reference.csv", index_col=0, float_precision="round_trip")
        require(len(ref) == CUT[ds], "calibration duration")
        require(list(ref.columns) == list(map(str, CFG["seeds"])), "calibration seeds")
        for r in frame.itertuples():
            lim = np.quantile(ref.values, CFG["capacity_quantiles"][r.tier])
            check(r.F_MW, lim, "capacity quantile")
            check(r.expected_pct, 100 * (ref.values > lim + EPS).mean(), "calibration expectation")
    return rows.set_index(["dataset", "tier"]).F_MW


def capacities(dataset):
    stats = json.loads((DATA / f"{dataset}_stats.json").read_text())
    whole = round(stats['mean'] / CFG["target"])
    raw = whole * np.array(CFG['capacity_weights'])
    gpu = np.floor(raw).astype(int)
    gpu[np.argsort(gpu - raw)[:whole - gpu.sum()]] += 1
    cpu = np.maximum(gpu * MODEL['cpu_per_gpu'], MODEL['cpu_node_floor'])
    pue = np.asarray(CFG['pue'])
    d = MODEL[dataset]
    idle = pue * gpu * (d["idle_gpu_kW"] + MODEL["it_per_card_kW"]) / 1000.
    beta = pue * (d["tdp_kW"] * MODEL["active_tdp"] - d["idle_gpu_kW"]) / 1000.
    return gpu, cpu, idle, beta


def events(start, end, executor, cores, T, gpu, cpu, idle, beta):
    """Integrate actual occupation between simultaneous event groups.

    A release and a start at an identical instant do not overlap. Integer hours
    are explicit dummy events, so each retained interval lies inside one bin.
    """
    n = len(gpu)
    ran = end > start
    k = executor[ran]
    m = len(k)
    ticks = np.r_[start[ran], end[ran], np.arange(T + 1)]
    step = np.zeros((len(ticks), n), np.int64)
    step[np.arange(m), k] = 1
    step[m:2*m] = -step[:m]
    cores_change = step * np.r_[cores[ran], cores[ran], np.zeros(T + 1, np.int64)][:, None]
    order = np.argsort(ticks)
    tau = ticks[order]
    dt = np.diff(tau)
    keep = dt > 0
    h = tau[:-1][keep].astype(int)
    occupied = step[order].cumsum(axis=0)[:-1][keep]
    cpu_used = cores_change[order].cumsum(axis=0)[:-1][keep]
    require((occupied >= 0) & (occupied <= gpu), "instantaneous GPU capacity")
    require((cpu_used >= 0) & (cpu_used <= cpu), "instantaneous CPU capacity")
    busy = np.stack([np.bincount(h, dt[keep] * count, minlength=T) for count in occupied.T], axis=1)
    peak = np.zeros(T)
    np.maximum.at(peak, h, idle.sum() + occupied @ beta)
    return busy, peak


def network(base, actual, buses):
    """Tree postorder accumulation and forward voltage sweep, independent of D."""
    loads = base.copy()
    loads[:, buses] += actual
    reactive = base * MODEL["power_factor_tangent"]
    edges = [(int(u) - 1, int(v) - 1, r, x) for _, u, v, r, x in GRID["branch"]]
    # Preserve branch file order. Verify it is parent-before-child.
    visited = {0}
    for a, b, _, _ in edges:
        require(a in visited and b not in visited, "radial order")
        visited.add(b)
    f = np.zeros((len(loads), len(edges)))
    q = np.zeros_like(f)
    for e in reversed(range(len(edges))):
        a, b, _, _ = edges[e]
        f[:, e] = loads[:, b]
        q[:, e] = reactive[:, b]
        loads[:, a] += f[:, e]
        reactive[:, a] += q[:, e]
    v = np.ones_like(loads)
    for e, (a, b, r, x) in enumerate(edges):
        v[:, b] = v[:, a] - (f[:, e] * r + q[:, e] * x) / GRID["kV"]**2
    check(loads[:, 0], base.sum(1) + actual.sum(1), "root MW balance")
    check(f[:, 0], base[:, 1:].sum(1) + actual.sum(1), "first branch MW balance")
    return f, v


def lines(flow, power, F):
    overload = np.abs(flow) - np.array(GRID["MW"])
    if np.isfinite(F):
        # Net residual rating. Do not subtract the conventional load again.
        overload = np.column_stack((overload, power.sum(1) - F))
    return 100. * np.mean(overload > EPS), np.maximum(0., overload).sum()


def check_trade(z, j, targets, T, n):
    w, p = z["w"], z["p"]
    require(w.shape == p.shape == (T, n, n), "bilateral arrays")
    require(np.isfinite(w).all() and np.isfinite(p).all(), "finite quotes")
    check(w, -w.swapaxes(1, 2), "bilateral volumes")
    check(p, p.swapaxes(1, 2), "bilateral prices")
    buy = np.maximum(w, 0.)
    req = np.zeros_like(buy)
    own, dest = j.owner.to_numpy(int) - 1, j.executor.to_numpy(int) - 1
    moved = own != dest
    h = j.arrival.to_numpy().astype(int)
    at = (h[moved], own[moved], dest[moved])
    np.add.at(req, at, j.pred.to_numpy()[moved])
    check(z["assigned"], req, "assigned whole predicted jobs")
    def daily(x):
        return x.reshape(-1, 24, n, n).cumsum(axis=1).reshape(x.shape)
    limits = daily(buy)
    require(daily(req) <= limits + EPS, "no use of future bilateral commitments")
    price = np.zeros(len(j))
    price[moved] = daily(buy * p)[at] / limits[at]
    check(j.unit_price, price, "volume-weighted price at arrival")
    check(j.amount, price * j.worked.to_numpy(), "metered payment")
    require(~moved | targets.mobile.to_numpy(), "migration eligibility")
    check(j.GB, targets.transfer_GB.to_numpy() * moved, "migrated GB")
    check(j.external, j.GB * MODEL["aud_GB"], "network cost")
    require(~moved | (j.ready + j.pred <= j.deadline + EPS), "predicted transfer deadline")
    require((j.deferral == 0) | ((~moved) & (j.deferral == 1) &
            (j.arrival + 1 + j.pred <= j.due + EPS)), "local deferral")
    arrival = j.arrival.to_numpy()
    delay = np.zeros(len(j))
    for i, k in zip(*np.where(req.sum(0) > 0)):
        idx = np.flatnonzero((own == i) & (dest == k))
        a = arrival[idx]
        service = (j.GB.to_numpy()[idx] * 8000 / MODEL["bandwidth_Mbps"] + MODEL["rtt_s"]) / 3600
        cumulative = service.cumsum()
        # Lindley recursion for a serial link, expressed as a prefix maximum.
        delay[idx] = np.maximum.accumulate(a - cumulative + service) + cumulative - a
    check(j.delay, delay, "serial link waiting and transfer")
    check(j.ready, arrival + j.deferral + delay, "release date")
    return moved, buy.sum(), req.sum()


def audit(r, window):
    dataset, seed = r["dataset"], int(r["seed"])
    path = OUT / ("holdout" if window == "holdout" else "") / dataset / r["tier"] / str(seed) / r["method"]
    t0 = CUT[dataset] if window == "holdout" else 0
    T = (MODEL[dataset]["days"] + MODEL["tail_days"]) * 24 - t0
    F = float(r["F_MW"]) if pd.notna(r["F_MW"]) else np.inf
    require((r["tier"] == "original") == (not np.isfinite(F)), "shared interface status")
    if np.isfinite(F):
        check(F, capacities_locked().loc[dataset, r["tier"]], "locked capacity", atol=1e-14)
    j = pd.read_parquet(path / "jobs.parquet", use_threads=False)
    c = pd.read_csv(path / "centers.csv").sort_values("dc")
    gpu, cpu, idle, beta = capacities(dataset)
    n = len(gpu)
    check(c.dc, np.arange(1, n + 1), "center IDs")
    check(c.gpu, gpu, "GPU count")
    a = source(dataset, seed)
    a = a.loc[a.arrival_time >= t0].reset_index(drop=True)
    require(j.id.is_unique and np.array_equal(j.id, a.job_id), "one row per input job in original order")
    require(j.arrival.is_monotonic_increasing, "arrival order")
    check(j.owner, a.owner, "origin ownership")
    require(j.executor.isin(c.dc), "valid executor")
    check(j.arrival, a.arrival_time - t0, "contract arrival")
    check(j.due, a.due_time - t0, "contract due time")
    check(j.deadline, a.deadline - t0, "hard deadline")
    check(j.pred, a.forecast / 3600., "declared duration")
    check(j.cpu, a.cpu_count, "CPU request")
    check(j.actual_reference, a.actual_runtime / 3600., "duration")
    unit = MODEL["aud_per_contract_unit"]
    check(j.revenue, a.min_price * unit, "signed revenue")
    require(j.start.isna() | ((j.start >= j.ready) & (j.start < T)), "start after release")
    require(j.finished.isna() | (j.finished <= T), "window")
    start = j.start.fillna(T).to_numpy()
    end = j.finished.fillna(T).to_numpy()
    logical_finish = start + a.actual_runtime.to_numpy() / 3600.
    completed = logical_finish <= T
    ok = completed & (logical_finish <= j.due.to_numpy())
    check(j.completed, completed, "whole job completed")
    check(j.finished, np.where(completed, logical_finish, np.nan), "non-preemptive finish")
    check(j.on_time, ok, "on time")
    check(j.worked, end - start, "charged occupation")
    check(j.delivered, ok * j.actual_reference, "delivered reference GPU hours")
    before_hard = completed & (logical_finish <= j.deadline.to_numpy())
    share = (logical_finish - j.due) / np.maximum(j.deadline - j.due, 1e-12)
    expected = np.where(ok, 0., np.where(before_hard, a.penalty_base * (1 - share) + a.penalty_max * share,
                                        a.penalty_dead)) * unit
    check(j.fine, expected, "one SLA charge per job")
    owner = j.owner.to_numpy(int) - 1
    executor = j.executor.to_numpy(int) - 1
    busy, peak = events(start, end, executor, a.cpu_count.to_numpy(), T, gpu, cpu, idle, beta)
    actual = idle + busy * beta
    require(peak <= F + EPS, "instantaneous shared supply")
    with np.load(path / "hourly.npz") as z:
        moved, planned, assigned = check_trade(z, j, a, T, n)
        if r["method"] in ("S1", "S3", "ND"):
            require(not moved.any() and planned <= EPS, "no trade permission")
        check(z["busy"], busy, "hourly GPU occupancy")
        check(z["instant_peak"], peak, "hourly max of instantaneous MW")
        check(z["actual"], actual, "active plus idle MW including PUE")
        if "event_mwh" in z:
            check(z["event_mwh"], actual.sum(1), "event integral")
        if "blocked_dc_h" in z:
            check(z["blocked_dc_h"].sum(), j.grid_wait.sum(), "grid head waiting")
        blocked = z["blocked_h"]
        require((blocked >= -EPS) & (blocked <= 1 + EPS), "blocking time")
        inp = prices().iloc[t0:t0 + T]
        check(z["rrp"], inp.RRP, "AEMO timestamp selection")
        dist = np.array(GRID["pct"]) / sum(GRID["pct"])
        base = inp.TOTALDEMAND.to_numpy()[:, None] * MODEL["base33_MW_at_10000"] / 10000 * dist
        check(z["base"], base, "background counted once")
        known = np.r_[np.full(24, MODEL["cold_demand"]), prices().TOTALDEMAND.to_numpy()]
        expected_base = known[t0:t0+T, None] * MODEL["base33_MW_at_10000"] / 10000 * dist
        check(z["base_pred"], expected_base, "lagged day-ahead background")
        rate = z["actual_rate"]
        require(rate.shape == actual.shape and np.isfinite(rate).all(), "actual tariff")
        if r["method"] in ("S1", "S2"):
            check(rate, np.broadcast_to(z["rrp"][:, None], actual.shape), "fixed price")
        buses = np.asarray(CFG["buses"]) - 1
        x = z["x"]
        confirmed = z["confirmed"]
        shortage = np.maximum(x.sum(1) - F, 0.)
        check((x - confirmed).sum(1), shortage, "external correction MW")
        if "shadow" in z:
            kappa = MODEL["admm"]["queue_value"] * gpu.sum() / (beta @ gpu)**2
            check(z["shadow"], shortage * kappa, "marginal capacity value")
        physical = idle + gpu * beta
        require((confirmed >= idle - EPS) & (confirmed <= physical + EPS), "confirmed power bounds")
        require(confirmed.sum(1) <= F + EPS, "shared reservation")
        f, v = network(base, actual, buses)
        pf, _ = network(expected_base, x, buses)
        cf, cv = network(expected_base, confirmed, buses)
        for key, value in (("actual_flow", f), ("actual_voltage", v)):
            if key in z:
                check(z[key], value, key)
        lo, hi = GRID["vlim"]
        require((v >= lo-EPS) & (v <= hi+EPS), "actual voltage")
        require((cv >= lo-EPS) & (cv <= hi+EPS), "confirmed voltage")
        plan_over, pre_mwh = lines(pf, x, F)
        actual_over, actual_mwh = lines(f, actual, F)
        require(actual_over == 0 and lines(cf, confirmed, F)[0] == 0, "network overload")

    def group(x, groupby=owner):
        return np.bincount(groupby, np.asarray(x, float), minlength=n)

    jobs = group(np.ones(len(j)))
    fee = (rate * actual).sum(0)
    buy = group(j.amount)
    sold = group(j.amount, executor)
    transfer, fines, customer = group(j.external), group(j.fine), group(j.revenue)
    profit = customer + sold - buy - fee - transfer - fines
    work = j.worked * moved
    delivered = j.delivered.sum()
    cost = (fee.sum() + transfer.sum()) / delivered if delivered else np.nan
    check(sold.sum(), buy.sum(), "balanced transfers")
    check(group(work).sum(), group(work, executor).sum(), "balanced card hours")
    center = dict(jobs=jobs, customer=customer, fines=fines, transfer=transfer, electricity=fee,
                  sold=sold, purchased=buy, sell_h=group(work, executor), buy_h=group(work),
                  profit=profit, energy=actual.sum(0), utilization=100 * busy.mean(0) / gpu,
                  sla=pct(group(~ok), jobs))
    for name, value in center.items():
        check(c[name], value, "center " + name)
    metrics = dict(profit=profit.mean(), coverage=100 * delivered / j.actual_reference.sum(),
                   cost=cost, peak=(base.sum(1) + actual.sum(1)).max(), plan_over=plan_over)
    for name, value in metrics.items():
        check(r[name], value, "main " + name)
    extra = dict(traded=work.sum(), electricity=fee.sum(), jobs=len(j), unfinished=(~completed).sum(),
                 dc_peak=actual.sum(1).max(), actual_over=actual_over, voltage_min=v.min(),
                 utilization=100 * busy.sum() / T / gpu.sum(), busy=busy.sum(), sla=100 * np.mean(~ok),
                 planned=planned, unassigned=planned-assigned, energy=actual.sum(),
                 migrated=moved.sum(), pre_mwh=pre_mwh, actual_mwh=actual_mwh)
    for name, value in extra.items():
        if name in r and pd.notna(r[name]):
            check(r[name], value, "other " + name)
    return dict(jobs=len(j), hours=T, peak_mw=peak.max(), min_voltage=v.min(), plan_over=plan_over,
                actual_over=actual_over, transfer_error=abs(buy.sum()-sold.sum()),
                profit_error=abs(r["profit"]-profit.mean()), energy_error=abs(busy.sum()-j.worked.sum()))


def record(pair):
    window, r = pair
    row = dict(window=window, **{k: r[k] for k in ("dataset", "tier", "seed", "method")})
    try:
        return {**row, **audit(r, window), "passed": 1, "error": ""}
    except Exception as exc:
        return {**row, "passed": 0, "error": f"{type(exc).__name__} {str(exc)[:500]}"}


def self_test():
    occ, peak = events(np.array([.5, 1., 1.]), np.array([1., 1.25, 2.]), np.array([0, 0, 1]),
                       np.array([1, 2, 2]), 2, np.array([1, 1]), np.array([2, 2]),
                       np.array([.01, .02]), np.array([.1, .2]))
    check(occ, [[.5, 0], [.25, 1]], "integration")
    check(peak, [.13, .33], "instantaneous")
    f, v = network(np.zeros((2, 33)), occ * .1, np.array([19, 4]))
    check(f[:, 0], [.05, .125], "common branch")
    require(v.min() < 1., "voltage drop")
    check(lines(f, occ * .1, .08), [100./66., .045], "shared line denominator")
    check(lines(f, occ * .1, np.inf), [0., 0.], "without shared line")
    # Simultaneous starts exceeding an actual card count must be rejected.
    try:
        events(np.array([0., .5]), np.array([1., 1.]), np.array([0, 0]),
               np.array([1, 1]), 1, np.array([1]), np.array([2]),
               np.array([.01]), np.array([.002]))
    except ValueError as exc:
        require(str(exc) == "instantaneous GPU capacity", "GPU check")
    else:
        raise AssertionError("did not catch overlapping jobs")
    print("Event integration, network and capacity audit checks passed.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--self-test", action="store_true")
    cli.add_argument("--windows", nargs="+", choices=["main", "holdout"], default=["main", "holdout"])
    args = cli.parse_args()
    if args.self_test:
        self_test()
        return
    tasks = []
    for window in args.windows:
        rows = pd.read_csv(OUT / f"{window}.csv")
        require(len(rows) and not rows.duplicated(["dataset", "tier", "seed", "method"]).any(),
                "duplicate or empty manifest")
        tasks.extend((window, row) for row in rows.to_dict("records"))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        df = pd.DataFrame(pool.map(record, tasks, chunksize=3))
    dest = OUT / "audit.csv"
    df.to_csv(dest, index=False)
    print(df.groupby("window").passed.agg(["sum", "count"]))
    if not df.passed.all():
        print(df[df.passed == 0].head(4).to_string(index=False))
        raise SystemExit(f"Audit failed. See {dest}")


if __name__ == "__main__":
    main()
