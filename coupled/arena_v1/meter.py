"""Offline accounting and visualisation only. Agents do not import this module."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.grid import C


def _ratio(x, y):
    """Ratio with empty denominators recorded as NA, including 0/0."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    out = np.divide(x, y, out=np.full(x.shape, np.nan), where=y != 0)
    return out if out.ndim else float(out)


def _check(left, right, label):
    if not np.allclose(left, right, rtol=1.e-8, atol=1.e-7):
        raise ValueError(f"{label} mismatch: {left} vs {right}")


def evaluate(jobs, centers, hours, cap, limits):
    """Audit one completed run. Owners and executors use distinct denominators."""
    c = centers.copy().reset_index(drop=True)
    cap, limits = np.asarray(cap), np.asarray(limits)
    if not jobs.job_id.is_unique or jobs.job_id.isna().any():
        raise ValueError("Each source job must occur exactly once")
    if not np.array_equal(c.dc, np.arange(4)) or cap.shape != (4,) or (cap <= 0).any():
        raise ValueError("Require sorted centers 0..3 and positive capacities")
    if not jobs.owner.isin(c.dc).all() or not jobs.executor.isin(c.dc).all():
        raise ValueError("Unidentified contract holder or execution site")
    owner, executor = (jobs[k].to_numpy(dtype=int) for k in ("owner", "executor"))
    done, ok, asked, remote = (jobs[k].to_numpy(dtype=bool) for k in
                                ("success", "on_time", "asked", "outsourced"))
    if (ok & ~done).any() or (remote != (owner != executor)).any() or (remote & ~asked).any():
        raise ValueError("Inconsistent delivery or auction provenance")
    ref = (jobs.actual*jobs.gpu).to_numpy(dtype=float)
    est = (jobs.est*jobs.gpu).to_numpy(dtype=float)
    deferred = jobs.deferred.fillna(0).to_numpy(dtype=float) > 0
    mw, busy, price, load, flow = (np.asarray(hours[k],float) for k in
                                    ("mw", "busy", "price", "load", "flow"))
    T = len(mw)
    if not T or not (mw.shape == busy.shape == price.shape == (T, 4)):
        raise ValueError("Require hourly (T,4) observations")
    if (busy < -1.e-7).any() or (busy > cap+1.e-7).any():
        raise ValueError("Inconsistent GPU occupancy")
    if flow.shape != (T,len(limits)) or not np.all(np.isfinite(limits) & (limits>0)):
        raise ValueError("Require finite positive line limits for each monitored line")
    if (np.abs(flow) > limits+1.e-5).any():
        raise ValueError("Line overload in metered results")
    if not np.all(np.isfinite(mw)) or not np.all(np.isfinite(price)):
        raise ValueError("Nonfinite observations")
    buses = np.asarray(C["buses30"])-1
    lmp_delta = (np.asarray(hours["lmp"])-np.asarray(hours["lmp0"]))[:, buses]
    _check(mw.sum(axis=1), (load-np.asarray(hours["base"])).sum(axis=1), "DC power")
    _check(c.electricity, (price*mw).sum(axis=0), "electricity")
    _check(c.profit, c.customer + c.sold - c.bought - c.electricity -
           c.transfer - c.fines - c.auction, "profit")

    def count(x, idx=owner):
        return np.bincount(idx, weights=np.asarray(x, float), minlength=4)

    for key, col, idx in [("transfer","transfer",owner), ("fines","fine",owner),
                          ("auction","inquiry",owner), ("bought","service",owner),
                          ("sold","service",executor), ("wins","outsourced",executor)]:
        _check(c[key], count(jobs[col],idx), key)
    _check(c.sold.sum(),c.bought.sum(),"inter-center transfers")
    if np.any(jobs.service[~remote | ~done].to_numpy()!=0):
        raise ValueError("Payment for a local or failed order")
    _check(c.profit.sum(), (c.customer-c.electricity-c.transfer-c.fines-c.auction).sum(),
           "consolidated profit")

    n = len(jobs)
    c["jobs"] = np.bincount(owner,minlength=4)
    c["executed"] = np.bincount(executor,minlength=4)
    c["local"] = count(~remote).astype(int)
    c["asked"] = count(asked).astype(int)
    c["outsourced"] = count(remote).astype(int)
    c["delivered_jobs"] = count(done).astype(int)
    c["on_time_jobs"] = count(ok).astype(int)
    c["executed_delivered"] = count(done,executor).astype(int)
    c["executed_on_time"] = count(ok,executor).astype(int)
    c["reference_h"] = count(ref)
    c["on_time_h"] = count(ok*ref)
    c["executed_reference_h"] = count(ref,executor)
    c["executed_on_time_h"] = count(ok*ref,executor)
    c["busy_h"] = busy.sum(axis=0)
    c["energy"] = mw.sum(axis=0)
    c["dc_peak"] = mw.max(axis=0)
    c["price_volatility"] = price.std(axis=0,ddof=0)
    c["price_feedback_mae"] = np.abs(lmp_delta).mean(axis=0)
    if "rrp" in hours:
        c["price_vs_rrp_mae"] = np.abs(price - np.asarray(hours["rrp"]).reshape(T,1)).mean(axis=0)
    c["utilization"] = 100*_ratio(c.busy_h,cap*T)
    c["on_time_pct"] = 100*_ratio(c.on_time_jobs,c.jobs)
    c["sla_pct"] = 100*_ratio(c.jobs-c.on_time_jobs,c.jobs)
    c["coverage"] = 100*_ratio(c.on_time_h,c.reference_h)
    c["executor_coverage"] = 100*_ratio(c.executed_on_time_h,c.executed_reference_h)
    c["executor_on_time_pct"] = 100*_ratio(c.executed_on_time,c.executed)
    c["market_share"] = 100*_ratio(c.wins,n)
    c["trade_share"] = 100*_ratio(c.wins,remote.sum())
    c["executor_share"] = 100*_ratio(c.executed,n)
    c["bid_win_pct"] = 100*_ratio(c.wins,c.bids)
    c["outsourcing_pct"] = 100*_ratio(c.outsourced,c.jobs)
    c["trade_success_pct"] = 100*_ratio(c.outsourced,c.asked)
    c["deferred_pct"] = 100*_ratio(count(deferred),c.jobs)
    c["shifted_work_pct"] = 100*_ratio(count(est*deferred),count(est))
    c["execution_cost_per_h"] = _ratio(c.electricity+count(jobs.transfer,executor),
                                       c.executed_on_time_h)
    # All four centers share a single time index. Peak aggregation precedes maximization.
    total = load.sum(axis=1)
    s = {k:float(c[k].sum()) for k in ["customer","sold","bought","electricity",
                                       "transfer","fines","auction"]}
    s.update({k:int(c[k].sum()) for k in ["registered","bids","wins"]})
    s.update(profit=float(c.profit.mean()), total_profit=float(c.profit.sum()),
             cost=_ratio(c.electricity.sum()+c.transfer.sum(),ref[ok].sum()),
             jobs=n, asked=int(asked.sum()), delivered_jobs=int(done.sum()),
             on_time_jobs=int(ok.sum()), reference_h=float(ref.sum()), on_time_h=float(ref[ok].sum()),
             busy_h=float(busy.sum()), utilization=100*_ratio(busy.sum(),cap.sum()*T),
             on_time_pct=100*_ratio(ok.sum(),n), sla_pct=100*_ratio((~ok).sum(),n),
             coverage=100*_ratio(ref[ok].sum(),ref.sum()),
             outsourcing_pct=100*_ratio(remote.sum(),n),
             trade_success_pct=100*_ratio(remote.sum(),asked.sum()),
             bid_win_pct=100*_ratio(remote.sum(),s["bids"]),
             deferred_pct=100*_ratio(deferred.sum(),n),
             shifted_work_pct=100*_ratio(est[deferred].sum(),est.sum()),
             peak=float(total.max()), valley=float(total.min()),
             swing=float(np.ptp(total)), dc_peak=float(mw.sum(axis=1).max()),
             energy=float(mw.sum()), line_congestion_pct=float(100*np.mean(
                 np.abs(flow) >= limits-1.e-6)),
             max_line_pct=float(100*np.max(np.abs(flow)/limits)),
             price_volatility=float(c.price_volatility.mean()),
             price_feedback_mae=float(c.price_feedback_mae.mean()))
    if "rrp" in hours:
        s["price_vs_rrp_mae"] = float(c.price_vs_rrp_mae.mean())
    return s,c


def plot(hours, path):
    """Display four DC meters together, and separate small multiples for every bus."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path=Path(path)
    path.mkdir(parents=True,exist_ok=True)
    t = np.arange(len(hours["mw"]))
    fig,axes=plt.subplots(3,1,figsize=(11,7),sharex=True,layout="constrained")
    for ax,key,ylabel in zip(axes,("mw","price","busy"),
                            ("Power (kW)","Price (AUD/MWh)","GPU-hours / h")):
        for i,(color,bus) in enumerate(zip(("#005F73","#CA6702","#693DA8","#278A61"),C["buses30"])):
            values=hours[key][:,i]*(1000 if key=="mw" else 1)
            ax.step(t, values,where="mid",label=f"DC{i+1} / bus {bus}",lw=1.3,
                    linestyle=("-","--","-.",":")[i],color=color)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].legend(loc="lower left",bbox_to_anchor=(0.,1.),frameon=False,ncol=4)
    axes[-1].set_xlabel("Settlement hour")
    fig.savefig(path/"sites.png",dpi=160)
    plt.close(fig)

    fig,axes=plt.subplots(6,5,figsize=(20,17),sharex=True,layout="constrained")
    for b,ax in enumerate(axes.flat):
        right=ax.twinx()
        ax.step(t,hours["load"][:,b],where="mid",lw=1.2,color="#125B93")
        right.step(t,hours["node_price"][:,b],where="mid",lw=.85,color="#C15E21")
        suffix=f"   DC{C['buses30'].index(b+1)+1}" if b+1 in C["buses30"] else ""
        ax.set_title(f"Bus {b+1}{suffix}",loc="left",fontsize=11)
        for a,color in ((ax,"#125B93"),(right,"#C15E21")):
            a.tick_params(axis="y",colors=color,labelsize=9)
            a.spines["top"].set_visible(False)
            a.ticklabel_format(useOffset=False,axis="y",style="plain")
        ax.tick_params(axis="x",labelsize=8)
        ax.grid(alpha=.12)
    fig.suptitle("IEEE 30   /   Blue left scale  •  demand in MW       Orange right scale  •  price in AUD/MWh",fontsize=16)
    fig.supxlabel("Settlement hour   /   vertical scales vary by bus",fontsize=12)
    fig.savefig(path/"nodes.png",dpi=130)
    plt.close(fig)
