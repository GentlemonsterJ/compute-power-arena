"""Audit terminal ND plans. This reads only the existing day-ahead schedules."""
from pathlib import Path

import numpy as np
import pandas as pd

import nd_shared
from src.ndane import coordinate
import sim


def profile_gaps(p: Path, grid, F, kappa, beta):
    with np.load(p / "hourly.npz") as z:
        x = z["x"]
        x0 = z["unshifted"]
        flex = z["flex"][::2] * beta
        a, g = grid.params(z["base_pred"], z["forecast_price"], z["W"], z["M"])
        k = np.full(len(x), kappa)
        lam = coordinate(a,g,x) + k[:,None] * np.maximum(0., x.sum(1) - F)[:,None]
        np.testing.assert_allclose(z["rate"],lam,atol=1e-10,rtol=0)
    days = pd.read_csv(p / "days.csv")
    assert len(days)*24 == len(x)
    ndays = len(days)
    gaps = np.empty((ndays,x.shape[1]))
    savings = np.empty_like(gaps)
    # Hold everyone else's profile and network weights fixed. Each deviation
    # must account for how it changes that center's own coordination tariff.
    for i in range(x.shape[1]):
        diag = g[:,i,i]
        lin = a[:,i] + (np.einsum("ij,ij->i",g[:,i],x) - diag*x[:,i])
        y = nd_shared.best_response(
            x0[:,i], flex[:,i], lin, 2*diag, F - (x.sum(1)-x[:,i]), k,
        )
        np.testing.assert_allclose(y.reshape(-1,2).sum(1), x[:,i].reshape(-1,2).sum(1),
                                   atol=1e-12, rtol=0.)
        trial = x.copy()
        trial[:,i] = y
        price = coordinate(a,g,trial)[:,i] + k*np.maximum(trial.sum(1)-F, 0.)
        savings[:,i] = (lam[:,i]*x[:,i] - price*y).reshape(-1,24).sum(1)
        gaps[:,i] = np.abs(y-x[:,i]).reshape(-1,24).max(axis=1)
    assert savings.min() > -1e-9
    row = pd.DataFrame({
        "day_1based":days.day+1,
        "iterations":days.inner,
        "solver_pass":days.ok,
        "step_change_MW":days.residual,
        "eps_MW":nd_shared.P["eps"],
        "best_response_residual_MW":gaps.max(axis=1),
        "br_above_eps":gaps.max(axis=1) > nd_shared.P["eps"],
        "max_unilateral_saving_AUD":np.maximum(0., savings.max(axis=1)),
    })
    for i in range(x.shape[1]):
        row[f"DC{i+1}_BR_gap_MW"] = gaps[:,i]
    return row


def main():
    grid = sim.grid()
    results = []
    for hold in (False,True):
        for ds in sim.CFG["datasets"]:
            station = sim.data(ds,sim.CFG["seeds"][0],hold)
            # beta and kappa are hardware constants, common to all seeds.
            for tier in ["original", *sim.CFG["capacity_quantiles"]]:
                F = sim.capacity(ds,tier)
                for seed in sim.CFG["seeds"]:
                    p = sim.path(ds,tier,seed,"ND",hold)
                    frame = profile_gaps(p,grid,F,station.kappa,station.beta)
                    results.append(frame.assign(dataset=ds,tier=tier,seed=seed,holdout=hold,method="ND"))
    report = pd.concat(results,ignore_index=True)
    fields = ["dataset","tier","seed","holdout","method"]
    report = report[fields + [k for k in report.columns if k not in fields]]
    print(report[report.br_above_eps].to_string(index=False))
    print(report.groupby("holdout").agg(days=("seed","size"),count_exceed=("br_above_eps","sum"),
          max_gap_MW=("best_response_residual_MW","max"), max_saving_AUD=("max_unilateral_saving_AUD","max")).to_string())
    report.to_csv(sim.R/"br_check.csv",index=False)


if __name__ == "__main__":
    main()
