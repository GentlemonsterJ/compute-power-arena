import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt

from .market import GRID

T = Path("tables")
F = Path("figures")
F.mkdir(exist_ok=True)
C = ["#155E89", "#D36428", "#168270", "#885695"]
ink = "#182F41"
mpl.rcParams.update(
    {
        "font.size": 10,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#b8c7d2",
        "axes.labelcolor": ink,
        "text.color": ink,
        "axes.titlecolor": ink,
        "axes.titleweight": "semibold",
        "legend.frameon": False,
        "axes.axisbelow": True,
        "xtick.color": "#415a6c",
        "ytick.color": "#415a6c",
        "grid.alpha": 0.24,
        "grid.color": "#8ea0ad",
        "lines.linewidth": 1.6,
        "figure.dpi": 115,
        "savefig.dpi": 166,
    }
)
dc = ["DC1", "DC2", "DC3", "DC4"]


def fig(title, subtitle, n=2, height=4.4):
    f, axs = plt.subplots(1, n, figsize=(12.3, height), squeeze=False)
    f.subplots_adjust(left=0.084, right=0.976, top=0.76, bottom=0.16, wspace=0.29)
    f.text(0.034, 0.902, title, fontsize=16, weight="bold")
    f.text(0.034, 0.832, subtitle, fontsize=10, color="#476273")
    for a in axs.flat:
        a.grid(axis="y")
    return f, axs[0]


def save(f, name):
    f.savefig(F / (name + ".png"), facecolor="white")
    f.savefig(F / (name + ".pdf"), facecolor="white")
    plt.close(f)


def dataset(data):
    title = {"kestrel": "Kestrel H100", "alibaba": "Alibaba Spot A100"}[data]
    pref = data + "_"
    c = pd.read_csv(T / "centers.csv")
    c = c[(c.dataset == data) & (c.shares == "B") & (c.target == 0.75)]
    f, axes = fig(
        title + "    |    Operating profit by contracting center",
        "Scenario B, 75% capacity target. Bars show means across five paired seeds, whiskers show sample SD.",
    )
    for a, methods, labels, t in [
        (axes[0], ["S1", "S3", "S4"], ["S1", "S3", "S4"], "IEEE 30  /  trading experiments"),
        (
            axes[1],
            ["Fixed", "Taking", "ND"],
            ["Fixed load", "Price-taking", "NDANE"],
            "IEEE 33  /  local scheduling",
        ),
    ]:
        for i, (m, l) in enumerate(zip(methods, labels)):
            g = c[c.method == m].groupby("dc").profit
            a.bar(
                np.arange(4) + 0.24 * (i - 1),
                g.mean() / 1000,
                0.225,
                color=C[i],
                label=l,
                yerr=g.std() / 1000,
                capsize=2,
                error_kw={"lw": 0.8, "ecolor": ink},
            )
        a.set_xticks(np.arange(4), dc)
        a.axhline(0, lw=0.8, color=ink)
        a.set_ylabel("Thousand AUD per window")
        a.set_title(t, loc="left", fontsize=11)
        a.legend(loc="lower right", ncol=1, fontsize=9)
    save(f, pref + "profit")
    root = Path("results/main") / data / "B75"
    M = []
    for seed in range(101, 106):
        j = pd.read_parquet(root / str(seed) / "S4/jobs.parquet")
        w = np.zeros((4, 4))
        np.add.at(w, (j.owner - 1, j.executor - 1), j.worked)
        np.fill_diagonal(w, 0)
        M.append(w)
    w = np.mean(M, 0)
    pd.DataFrame(w, index=dc, columns=dc).to_csv(T / (pref + "trade_matrix.csv"))
    f, axes = fig(
        title + "    |    Work transferred across centers",
        "IEEE 30  /  S4  /  Mean metered GPU-hours across five seeds. Rows pay for compute, columns supply it.",
        height=5.0,
    )
    a = axes[0]
    a.grid(False)
    im = a.imshow(w, cmap="Blues")
    for i in range(4):
        for j in range(4):
            a.text(
                j,
                i,
                "–" if i == j else f"{w[i, j]:.1f}",
                ha="center",
                va="center",
                color="white" if w[i, j] > w.max() * 0.5 else ink,
            )
    a.set_xticks(np.arange(4), dc)
    a.set_yticks(np.arange(4), dc)
    a.set(xlabel="Executing center", ylabel="Contracting center")
    a = axes[1]
    for off, vec, l, col in [(-0.17, w.sum(1), "Bought", C[0]), (0.17, w.sum(0), "Sold", C[1])]:
        a.bar(np.arange(4) + off, vec, 0.32, label=l, color=col)
    a.set_xticks(np.arange(4), dc)
    a.set_ylabel("GPU-hours")
    a.legend()
    save(f, pref + "trade")
    z = {m: np.load(root / "101" / m / "hourly.npz") for m in ["S3", "S4", "ND", "Fixed"]}
    x = z["S4"]
    horizon = len(x["x"])
    sub = "First seven days  /  Scenario B  /  75% capacity target  /  Seed 101  /  S4  /  IEEE 30"
    grid = GRID[30]
    line = lambda ax, k, y: ax.plot(np.arange(len(y)), y, color=C[k], lw=1.25, label=dc[k])
    f, axes = fig(title + "    |    Compute and power at each site", sub)
    for k in range(4):
        line(axes[0], k, x["busy"][:168, k])
        line(axes[1], k, x["actual"][:168, k] * 1000)
    for a, l in zip(axes, ["Occupied cards, hourly average", "Facility power (kW)"]):
        a.set(xlim=(0, 168), xlabel="Elapsed hours", ylabel=l, xticks=np.arange(0, 169, 24))
    axes[0].legend(ncol=4, fontsize=8)
    save(f, pref + "compute")
    f, axes = fig(title + "    |    Grid loads and prices", sub)
    base = x["base"]
    base[:, grid.b] += x["actual"]
    for a, y, l in zip(axes, [base, x["actual_nodal"]], ["Node demand (MW)", "Settled price (AUD/MWh)"]):
        a.plot(y[:168], color="#c9d2d9", alpha=0.52, lw=0.8)
        for k, b in enumerate(grid.b):
            a.plot(y[:168, b], lw=1.25, label="Bus " + str(b + 1), color=C[k])
        a.set(xlim=(0, 168), xlabel="Elapsed hours", ylabel=l, xticks=np.arange(0, 169, 24))
    axes[0].legend(fontsize=8, ncol=2)
    axes[1].text(
        0.02, 0.94, "Uncongested prices overlap", transform=axes[1].transAxes, va="top", fontsize=9
    )
    save(f, pref + "grid")
    f, axes = fig(
        title + "    |    Transmission and price feedback",
        "All days  /  S4  /  Seed 101. Adder equals simulated LMP with DC demand minus LMP without DC demand.",
    )
    a = axes[0]
    a.grid(False)
    im = a.imshow(
        (100 * abs(x["actual_flow"]) / grid.limits).T,
        interpolation="nearest",
        extent=[0, horizon / 24, 41.5, 0.5],
        cmap="viridis",
        vmin=0,
        vmax=100,
        aspect="auto",
    )
    f.colorbar(im, ax=a, label="Line loading (%)")
    a.set(xlabel="Elapsed days", ylabel="Branch ID")
    a = axes[1]
    s = scenario_for_plot(data)
    p = x["actual_rate"][:, 0] - s.rrp
    a.plot(np.arange(horizon) / 24, p, color=C[0], lw=0.9)
    a.set(xlabel="Elapsed days", ylabel="Bus 4 price adder (AUD/MWh)", xlim=(0, horizon / 24))
    save(f, pref + "lines")
    f, axes = fig(
        title + "    |    Matching changes where work runs",
        "IEEE 30  /  S3 and S4 use the same electricity feedback  /  Seed 101  /  Full window",
    )
    for i, (m, l) in enumerate([("S3", "Local execution"), ("S4", "Bilateral trading")]):
        arr = z[m]["busy"]
        axes[0].bar(np.arange(4) + 0.34 * (i - 0.5), arr.sum(0) / 1000, 0.32, label=l, color=C[i])
        axes[1].plot(
            np.arange(horizon // 24) + 1, arr[:, 3].reshape(-1, 24).sum(1), label=l, color=C[i], lw=1.4
        )
    axes[0].set_xticks(np.arange(4), dc)
    axes[0].set_ylabel("Thousand GPU-hours")
    axes[0].legend(fontsize=9)
    axes[1].set(xlabel="Day", ylabel="Daily GPU-hours at DC4")
    save(f, pref + "before_after")
    g = GRID[33]
    nd = z["ND"]
    f, axes = fig(
        title + "    |    Distribution network",
        "IEEE 33  /  NDANE (Adapted)  /  Seed 101  /  Full window. The dashed line marks the lower voltage bound.",
    )
    a = axes[0]
    a.grid(False)
    im = a.imshow(
        (100 * abs(nd["actual_flow"]) / g.limits).T,
        interpolation="nearest",
        extent=[0, horizon / 24, 32.5, 0.5],
        cmap="viridis",
        vmin=0,
        vmax=100,
        aspect="auto",
    )
    f.colorbar(im, ax=a, label="Line loading (%)")
    a.set(xlabel="Elapsed days", ylabel="Branch ID")
    a = axes[1]
    for i, b in enumerate(g.b):
        a.plot(
            np.arange(horizon) / 24,
            nd["actual_voltage"][:, b],
            label="Bus " + str(b + 1),
            color=C[i],
            lw=0.8,
        )
    a.axhline(0.95, color=ink, ls="--")
    a.set(xlabel="Elapsed days", ylabel="Voltage (p.u.)", xlim=(0, horizon / 24), ylim=(0.945, 1.007))
    a.legend(ncol=4, fontsize=8, loc="lower center")
    save(f, pref + "voltage")


def scenario_for_plot(data):
    from .workload import scenario

    return scenario(data, 101, "B", 0.75)


def curves():
    root = Path("results/native")
    f, axes = fig(
        "Mechanism checks    |    Iterative convergence",
        "Left, the first lower-market solve with 24-hour profiles. Right, a deliberately congested two-hour test.",
    )
    a, b = axes
    z = np.load(root / "p2p/000.npz")["hist"]
    for i, label in [(1, "Bilateral quantity mismatch"), (2, "Price change")]:
        a.semilogy(z[:, 0], z[:, i], label=label, color=C[i - 1])
    a.axhline(0.00002, ls="--", color=C[1], lw=1)
    a.set(xlabel="Dual consensus ADMM iteration", ylabel="Residual (log scale)")
    a.legend(fontsize=9)
    y = np.load(root / "congestion_suggested.npz")["hist"]
    b.semilogy(y[:, 0], y[:, 3], label="Excess flow", color=C[1])
    b.semilogy(y[:, 0], y[:, 5], label="Largest line weight", color=C[0])
    b.axhline(0.001, ls="--", lw=1, color=C[1])
    b.set(xlabel="NDANE outer iteration", ylabel="Excess (MW) or weight, log scale")
    b.legend(fontsize=9, loc="lower right")
    save(f, "convergence")
    f, axes = fig(
        "Reconstructed cases    |    Outer-loop limits",
        "These two runs did not reach a joint solution. The three-site voltage feasibility check is independent of the weight update.",
    )
    a, b = axes
    for i, p in enumerate(["local", "p2p"]):
        h = np.array(json.load(open(root / p / "summary.json"))["history"])
        a.semilogy(h[:, 0], h[:, 1], label=["No trading", "Trading"][i], color=C[i])
    a.axhline(0.001, ls="--", color=ink, lw=1)
    a.set(xlabel="Outer iteration", ylabel="Maximum power residual (MW)")
    a.legend()
    z = np.load(root / "nd33" / "result.npz")["hist"]
    b.plot(z[:, 0], z[:, 4], label="Voltage violation", color=C[1], lw=0.8)
    b.axhline(0.018992511400437846, ls="--", color=ink, lw=1, label="LP lower bound")
    b.set(xlabel="Outer iteration", ylabel="Maximum shortfall (p.u.)", ylim=(0, 0.04))
    b.legend(fontsize=9, loc="lower left")
    save(f, "nonconvergence")


if __name__ == "__main__":
    for d in ("alibaba", "kestrel"):
        dataset(d)
    curves()
