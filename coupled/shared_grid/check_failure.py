"""Independent sensitivity for one flagged holdout day. No baseline file is rewritten."""
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

import nd_shared
from src.ndane import coordinate
import sim

TASK = ("kestrel", "medium", 104, "ND", True)
DAY = 8  # counted from one in this diagnostic and its output


def residuals(result, dom, F, kappa):
    """Simultaneous ex post deviations at a fixed profile, not damped GS steps."""
    x, a, g = (result[key] for key in ("x", "a", "g"))
    prices = coordinate(a, g, x) + kappa * np.maximum(0., x.sum(1) - F)[:, None]
    np.testing.assert_allclose(prices, result["lam"], rtol=0., atol=1e-10)
    gains, distances = [], []
    for i in range(x.shape[1]):
        diag = g[:, i, i]
        cross = np.einsum("ij,ij->i", g[:, i], x) - diag*x[:, i]
        others = x.sum(1) - x[:, i]
        response = nd_shared.best_response(
            dom.x0[:, i], dom.flex[:, i], a[:, i]+cross, 2*diag, F-others,
            np.full(len(x), kappa),
        )
        distances.append(np.max(np.abs(response-x[:, i])))
        trial = x.copy()
        trial[:, i] = response
        lam = coordinate(a, g, trial)[:, i] + kappa*np.maximum(trial.sum(1)-F, 0.)
        gains.append(float(x[:, i] @ prices[:, i] - response @ lam))
        # Cross-check each pair independently, including exact kink candidates.
        for k, cap in enumerate(dom.flex[:, i]):
            if cap <= 0:
                continue
            h = slice(2*k, 2*k+2)
            y = dom.x0[h, i]
            def cost(z):
                own = y + np.array([-z, z])
                return own @ (
                    a[h, i]+cross[h]+diag[h]*own + kappa*np.maximum(own+others[h]-F, 0.)
                )
            root = minimize_scalar(cost, bounds=(0.,cap), method="bounded", options={"xatol":1e-14})
            kinks = np.clip((F-others[h]-y)*[-1,1], 0, cap)
            obj = min(root.fun, cost(0), cost(cap), cost(kinks[0]), cost(kinks[1]))
            assert abs(obj - response[h] @ lam[h]) < 1e-9
    return {
        "best_response_residual_MW": max(distances),
        "max_unilateral_saving_AUD": max(0., max(gains)),
        **{f"DC{i+1}_BR_gap_MW": d for i,d in enumerate(distances)},
    }


def one_run(limit):
    # Both runs start at simulation time 0. Only the in-process iteration
    # ceiling changes; every patch is restored on exit, including exceptions.
    solve_original = nd_shared.solve_nd
    settle_original = sim.settle
    day_count = 0
    row = dict(dataset=TASK[0], tier=TASK[1], seed=TASK[2], method=TASK[3], holdout=TASK[4],
               day_1based=DAY, iteration_cap=limit, eps_MW=nd_shared.P["eps"])
    logs = {}

    def solve_and_check(grid, base, price, dom, F, kappa):
        nonlocal day_count
        result = solve_original(grid, base, price, dom, F, kappa)
        day_count += 1
        if day_count == DAY:
            row.update(
                converged=result["converged"], iterations=int(result["hist"][-1,1]),
                step_change_MW=result["hist"][-1,2], **residuals(result, dom, F, kappa)
            )
        return result

    def collect(*args, **kwargs):
        settled = settle_original(*args, **kwargs)
        logs["jobs"] = settled[2]
        logs["hourly"] = settled[3]
        return settled

    with patch.dict(nd_shared.P, {"max":limit}), patch.object(
        nd_shared,"solve_nd",solve_and_check
    ), patch.object(sim,"settle",collect):
        total, centers = sim.simulate(TASK, save=False)
    assert day_count==total["days"]
    for key in ("days","failed_days","profit","cost","coverage","peak","plan_over",
                "actual_over","electricity","scarcity_charge","delivered","unfinished"):
        row["window_"+key]=total[key]
    for i, v in enumerate(centers.profit):
        row[f"window_DC{i+1}_profit_AUD"] = v
    return row, logs


def main():
    original = nd_shared.P["max"]
    assert original == 100
    baseline, ref = one_run(original)
    assert not baseline["converged"]
    rows = []
    for limit in (original, 1000, 10000):
        row, replay = (baseline.copy(),ref) if limit == original else one_run(limit)
        assert nd_shared.P["max"] == original
        for key in ("profit","cost","coverage","peak","plan_over","electricity","scarcity_charge"):
            row["delta_window_"+key]=row["window_"+key] - baseline["window_"+key]
        j, q = ref["jobs"], replay["jobs"]
        np.testing.assert_array_equal(j.id, q.id)
        row["changed_starts"] = int((~np.isclose(j.start,q.start,rtol=0.,atol=1e-10,equal_nan=True)).sum())
        row["changed_on_time"] = int((j.on_time != q.on_time).sum())
        for key in ("x","confirmed","actual","shadow"):
            d = np.abs(ref["hourly"][key] - replay["hourly"][key])
            assert not d[:24*(DAY-1)].any()
            row["max_delta_"+key] = d.max()
        rows.append(row)
        if row["converged"]:
            break
    result = pd.DataFrame(rows)
    result.to_csv(sim.R/"nd_failure.csv",index=False)
    print(result.T.to_string())


if __name__ == "__main__":
    main()
