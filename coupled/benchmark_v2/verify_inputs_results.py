"""Independent read-only replay audit. See logs/verified.log. No simulation imports."""

import hashlib
import json
from itertools import product
from pathlib import Path
import sys
import traceback
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "config.json").read_text())
MODEL = json.loads((ROOT / "configs/model.json").read_text())
SITES = json.loads((ROOT / "configs/sites.json").read_text())


def check(a, b):
    np.testing.assert_allclose(a, b, atol=2e-8, rtol=1e-10, equal_nan=False)


def events(df, when, who, value, H):
    t = df[when].fillna(-1).to_numpy()
    mask = (t >= 0) & (t < H)
    idx = np.floor(t[mask]).astype(int) * 4 + df[who].to_numpy()[mask] - 1
    return np.bincount(
        idx, weights=np.broadcast_to(value, len(df))[mask], minlength=H * 4
    ).reshape(H, 4)


def history(src, n):
    # Leave all hours from t onwards out of each 24-hour predictor.
    warm = CFG["warm"]
    s = src.assign(hour=src.arrival + warm)
    h = np.stack(
        [
            events(s, "hour", "owner", src.est * mask, n + warm)
            for mask in [1, src.transferable, src.arrival + 1 + src.est <= src.due]
        ],
        axis=-1,
    )
    y = []
    for t in range(warm, n + warm):
        a = h[max(0, t - CFG["max_history_days"] * 24) : t]
        if len(a) % 24:
            a = np.pad(
                a.astype(float),
                ((24 - len(a) % 24, 0), (0, 0), (0, 0)),
                constant_values=np.nan,
            )
        y.append(np.nanmean(a.reshape(-1, 24, 4, 3), axis=0))
    return np.stack(y)


def verify_path(folder, src, metadata, n, reference, expected_hist, external):
    H = n + CFG["tail"]
    d = json.loads((folder / "done.json").read_text())
    assert all(d[k] == v for k, v in metadata.items()) and d["rounds"] == n
    j = pd.read_parquet(folder / "jobs.parquet")
    assert j.job_id.is_unique and set(j.executor) <= set(range(1, 5))
    pd.testing.assert_frame_equal(
        j[src.columns], src, check_exact=True, check_dtype=False
    )
    rows = pd.read_csv(folder / "rounds.csv")
    dc = pd.read_csv(folder / "centers.csv")
    for out in rows, dc:
        assert all((out[k] == v).all() for k, v in metadata.items())
        assert (out.phase == np.where(out["round"] <= n, "test", "tail")).all()
    check(rows["round"], np.arange(1, H + 1))
    check(dc["round"], np.repeat(np.arange(1, H + 1), 4))
    check(dc.dc, np.tile(np.arange(1, 5), H))
    check(dc.capacity, np.tile(d["cap"], H))
    with np.load(folder / "plans.npz") as a:
        check(a["forecast_input"], expected_hist)
        for k, arr in enumerate(["forecast_demand", "forecast_price"]):
            check(
                a[arr],
                external[: n + 23, :, k].mean(1)[np.arange(n)[:, None] + np.arange(24)],
            )
        init = {k: a[k][0] for k in ["book", "expected_old", "x0", "forecast_input"]}
        for k, in_key in [("converged", "ok"), ("inner", "inner"), ("outer", "outer")]:
            check(rows[k][:n], a[in_key])
        check(rows.converged.sum(), d["converged"])
        w = a["w"][:, 0]
        price = a["price"][:, 0]
        claims = a["assigned"]
    with np.load(folder / "iterations.npz") as it:
        for col, key in [("inner", "inner_trace"), ("outer", "hist")]:
            ids = it[key][:, 0].astype(int)
            assert len(ids) == d[col] and (ids >= 1).all()
            check(np.bincount(ids, minlength=n + 1)[1:], rows[col][:n])
    warm = j[j.arrival < 0]
    opening = np.stack([dc[k][:4] for k in ("backlog", "running")])
    warmstate = np.stack(
        [warm.start.fillna(np.inf) < 0, warm.end.fillna(np.inf) < 0, warm.settled < 0]
    )
    attrs = [d[k] for k in ("hash", "grid", "idle", "beta", "cap")]
    if reference:
        z, op, ws, params = reference
        assert attrs == params and np.array_equal(ws, warmstate)
        check(opening, op)
        for k, v in init.items():
            check(v, z[k])
    else:
        reference.extend([init, opening, warmstate, attrs])
    active = j.start.notna()
    assert j.end.notna().equals(active) and (j.ready >= j.arrival).all()
    assert (j.start[active] >= j.ready[active]).all() and (
        j.start[active] < j.hard[active]
    ).all()
    completed = active & (j.start + j.actual + j.outbound <= j.hard)
    check(j.end[active], np.minimum(j.hard, j.start + j.actual)[active])
    check(j.settled, np.where(completed, j.end + j.outbound, j.hard))
    assert np.array_equal(
        j.status,
        np.where(
            completed, np.where(j.settled <= j.due, "on_time", "late"), "terminated"
        ),
    )
    check(
        j.fine,
        np.where(
            completed,
            np.maximum(j.settled - j.due, 0) * j.delay_penalty_rate,
            j.termination_penalty,
        ),
    )
    assert (
        j.termination_penalty + 1e-8 >= j.delay_penalty_rate * (j.hard - j.due)
    ).all()
    assert (j.outsourced == (j.executor != j.owner)).all()
    t = j[j.outsourced]
    assert t.transferable.all() and (t.arrival >= 0).all()
    if metadata["method"] != "P2P-CSM":
        assert t.empty
    check(j.payment, j.outsourced * completed * j.contract * j.unit_price)
    check(
        j.transfer,
        j.outsourced
        * (j.input_data_size + j.output_data_size)
        * MODEL["aud_GB"]
        * np.array(SITES["fee_factor"])[j.executor - 1],
    )
    ix = np.triu_indices(4, 1)
    weights = np.zeros((n, 4, 4))
    weights[:, ix[0], ix[1]] = w
    targets = np.maximum(weights - weights.transpose(0, 2, 1), 0)
    assert (claims <= targets + 1e-8).all()
    check(rows.plan_trade_h[:n], targets.sum((1, 2)))
    edges = np.zeros((4, 4), int)
    edges[ix] = np.arange(6)
    edges += edges.T
    assigned = np.zeros_like(claims)
    tick = np.floor(t.arrival).astype(int)
    check(t.unit_price, price[tick, edges[t.owner - 1, t.executor - 1]])
    np.add.at(assigned, (tick, t.owner - 1, t.executor - 1), t.est)
    check(claims, assigned)
    # Rebuild energy from half-open running intervals using cumulative card-hours.
    start = j[active]
    with np.load(folder / "meter.npz") as m:
        meter = m["meter_mw"]
        check(m["external"], external[24:].reshape(-1, 2))
        for i in range(4):
            a = start[start.executor == i + 1]
            z = np.arange(H * 4 + 1) * 0.25

            def integrate(x):
                u = np.sort(x.to_numpy())
                k = np.searchsorted(u, z)
                return z * k - np.r_[0.0, u.cumsum()][k]

            busy = np.diff(integrate(a.start) - integrate(a.end)) * 4
            check(meter[:, i], d["idle"][i] + d["beta"][i] * busy)
        electric = (meter * m["price"]).reshape(H, 4, 4).sum(1) * 0.25
    # Test cohort accounting excludes warm contracts but includes their post-zero energy.
    a = j[j.arrival >= 0]

    def booking(when="arrival", who="owner", value=1):
        return events(a, when, who, value, H)

    finished = a.status != "terminated"
    ledger = dict(
        revenue=booking(value=a.customer),
        sold=booking("settled", "executor", a.payment),
        bought=booking("settled", value=a.payment),
        fines=booking("settled", value=a.fine),
        transfer=booking(value=a.transfer),
        electricity=electric,
    )
    ledger["profit"] = sum(
        sign * v for sign, v in zip([1, 1, -1, -1, -1, -1], ledger.values())
    )
    ledger.update(
        cumulative_profit=ledger["profit"].cumsum(axis=0),
        arrivals=booking(),
        started=booking("start", "executor"),
        failed=booking("settled", value=~finished),
        completed=booking("settled", value=finished),
        ontime=booking("settled", value=a.status == "on_time"),
        ref_h=booking(value=a.actual),
        ontime_h=booking("settled", value=a.actual * (a.status == "on_time")),
    )
    for k, v in ledger.items():
        check(dc[k], v.ravel())
        check(rows[k], v.sum(1))
    check(rows.bought, rows.sold)
    check(rows.trades, booking(value=a.outsourced).sum(1))
    check(rows.assigned_h, booking(value=a.est * a.outsourced).sum(1))
    check(rows.profit.sum() / 4, d["profit"])
    assert len(a) == d["orders"] and len(t) == d["trades"]
    return np.array([1, n, H, len(a), len(t), a.start.isna().sum(), (~finished).sum()])


def run(scope, log):
    assert __debug__ and scope in ("smoke", "runs")
    n, seeds = (12, [101]) if scope == "smoke" else (CFG["hours"], CFG["seeds"])
    h = pd.read_csv(ROOT / "inputs/cohorts.csv")
    raw = pd.read_csv(ROOT.parent / "arena_time/aemo_5min.csv")[
        ["TOTALDEMAND", "RRP"]
    ].to_numpy()
    grid = raw.reshape(-1, 4, 3, 2).mean(2)
    tally = np.zeros(7, int)
    for ds, offs in CFG["windows"].items():
        for off, seed in product(offs, seeds):
            f = ROOT / f"inputs/{ds}_{off}_{seed}.parquet"
            digest = hashlib.sha256(f.read_bytes()).hexdigest()
            assert set(
                h[(h.dataset == ds) & (h.offset == off) & (h.seed == seed)].sha256
            ) == {digest}
            src = pd.read_parquet(f).query("arrival < @n").reset_index(drop=True)
            src.owner += 1
            hist = history(src, n)
            ref = []
            for method in CFG["methods"]:
                folder = ROOT / scope / f"{ds}_{off}" / str(seed) / method
                print(folder.relative_to(ROOT), file=log, flush=True)
                meta = dict(dataset=ds, offset=off, seed=seed, method=method)
                tally += verify_path(
                    folder,
                    src,
                    meta,
                    n,
                    ref,
                    hist,
                    grid[off - 24 : off + n + CFG["tail"]],
                )
    print(
        "PASS",
        scope,
        "paths, decisions, hours incl. tails, orders, delegated, never started, terminated",
        tally,
        file=log,
    )
    print("PASS", scope, tally)


if __name__ == "__main__":
    with (ROOT / "logs/verified.log").open("w") as log:
        try:
            run(sys.argv[1] if len(sys.argv) > 1 else "runs", log)
        except Exception:
            traceback.print_exc(file=log)
            raise
