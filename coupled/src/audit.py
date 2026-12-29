"""Read saved records back independently, including failed stress tests."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .market import GRID
from .workload import scenario


def check(key):
    root, task = key
    root = Path(root)
    r = pd.read_csv(root / "summary.csv").iloc[0]
    s = scenario(r.dataset, int(r.seed), r.shares, r.target, r.active)
    j = pd.read_parquet(root / "jobs.parquet")
    a = np.load(root / "hourly.npz")
    c = pd.read_csv(root / "centers.csv")

    def same(x, y):
        np.testing.assert_allclose(x, y, atol=1e-6, rtol=1e-8)

    assert np.array_equal(j.id, s.id) and j.id.is_unique and len(j) == r.jobs
    same(j.arrival, s.arr)
    same(j.actual_reference, s.runtime)
    same(j.due, s.due)
    same(j.owner, s.owner + 1)
    moved = j.executor != j.owner
    assert np.all(s.mobile[moved])
    assert np.all(j.ready >= j.arrival)
    ix = j.start.notna()
    assert np.all(j.start[ix] >= j.ready[ix])
    same((j.finished.fillna(s.T) - j.start.fillna(s.T)).to_numpy(), j.worked)
    same(j.finished[j.completed] - j.start[j.completed], s.runtime[j.completed])
    same(j.delivered, np.where(j.finished <= s.due, s.runtime, 0))
    same(j.fine[j.on_time], 0)
    after = ~j.completed | (j.finished > s.deadline)
    same(j.fine[after], s.dead[after])
    late = ~after & ~j.on_time
    f0 = (j.finished[late] - s.due[late]) / (s.deadline[late] - s.due[late])
    same(j.fine[late], s.fine1[late] * f0 + s.fine0[late] * (1 - f0))
    assert np.all(s.runtime > 0)
    same(c.sold.sum(), c.purchased.sum())
    same(j.amount.sum(), c.sold.sum())
    same(j.worked[moved].sum(), r.traded)
    same(j.external.sum(), r.external)
    same(j.revenue.sum() - j.fine.sum() - j.external.sum() - r.electricity, c.profit.sum())
    same(c.profit.mean(), r.profit)
    same((r.electricity + r.external) / j.delivered.sum(), r.cost)
    same(100 * j.delivered.sum() / s.runtime.sum(), r.coverage)
    # Physical capacity at every start and end, including horizon truncation.
    for i in range(4):
        k = ix & (j.executor == i + 1) & (j.start < s.T)
        events = np.r_[j.start[k].to_numpy(), j.finished[k].fillna(s.T).to_numpy()]
        change = np.r_[np.ones(k.sum()), -np.ones(k.sum())]
        order = np.lexsort((change, events))
        assert change[order].cumsum().max(initial=0) <= s.cap[i]
        assert (change * np.tile(s.cpu_req[k], 2))[order].cumsum().max(initial=0) <= s.cpu[i]
    x = a["actual"]
    same(x, r.scale * (s.idle + a["busy"] * s.beta))
    same(j.worked.sum(), a["busy"].sum())
    same((x * a["actual_rate"]).sum() / r.scale, r.electricity)
    same((x.sum(1) + a["base"].sum(1)).max(), r.peak)
    g = GRID[r.grid]
    if r.grid == 33:
        f, v = g.network(a["base"], x)
        same(v, a["actual_voltage"])
        pf, _ = g.network(a["base_pred"], a["x"])
        same(a["x"].reshape(-1, 2, 4).sum(1), a["x0"].reshape(-1, 2, 4).sum(1))
        if r.method == "ND":
            same(a["lam"], a["nodal"][:, g.b])
    else:
        p = a["base"]
        p[:, g.b] += x
        same(a["actual_gen"].sum(1), p.sum(1))
        f = a["actual_gen"] @ g.h.T - p @ g.ptdf.T
        pf = a["pre_dispatch_flow"]
        same(a["rounds"].shape[0], r.outer)
    same(a["actual_flow"], f)
    same(100 * ((np.abs(pf) - g.limits) > 1e-8).mean(), r.plan_over)
    same(100 * ((np.abs(f) - g.limits) > 1e-8).mean(), r.actual_over)
    same((~a["converged"]).sum(), r.failed_days)
    return dict(
        path=str(root),
        task=task,
        jobs=len(j),
        days=len(a["converged"]),
        solved=int(sum(a["converged"])),
        passed=1,
    )


def main():
    paths = [
        (r, task)
        for task in ("main", "bridge", "replay", "power", "weights", "scale")
        for r in pd.read_csv("results/" + task + ".csv").path
    ]
    with ProcessPoolExecutor(max_workers=12) as pool:
        out = pd.DataFrame(pool.map(check, paths, chunksize=4))
    out.to_csv("tables/audit.csv", index=False)
    print(out.groupby("task").sum(numeric_only=True))


if __name__ == "__main__":
    main()
