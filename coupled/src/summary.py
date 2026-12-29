from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from .market import M30, M33
from .workload import scenario

T = Path("tables")
NAMES = {
    "S1": "S1 No Trading · Fixed",
    "S2": "S2 P2P-CSM (Batch Adapted) · Fixed",
    "S3": "S3 No Trading · Feedback",
    "S4": "S4 P2P-CSM (Batch Adapted) · Feedback",
    "Central30": "Centralized Trade · Feedback",
    "Fixed": "Fixed Load",
    "Taking": "Independent Price-Taking",
    "Unaware": "Network-Unaware Game",
    "ND": "NDANE (Adapted)",
    "Social": "Centralized Cost",
    "Local30on33": "P2P local (Adapted, no trade)",
}
KEYS = ["profit", "cost", "coverage", "peak", "plan_over"]
LABELS = [
    "Method",
    "Operating Profit ↑",
    "Cost per GPU-hour ↓",
    "On-time Workload Coverage (%) ↑",
    "Peak Load (MW) ↓",
    "Planned Line Overload Rate (%) ↓",
]


def table(rows, d, n, methods):
    vals = rows[rows.dataset == d]
    data = []
    for k in methods:
        x = vals[vals.method == k]
        assert len(x) == 5 and x.seed.nunique() == 5
        data.append(
            [NAMES[k]]
            + [
                f"{x[f].mean():.{digits}f} ± {x[f].std():.{digits}f}"
                for f, digits in zip(KEYS, [2, 6, 5, 6, 3])
            ]
        )
    f = pd.DataFrame(data, columns=LABELS)
    root = T / f"{d}_{n}"
    f.to_csv(root.with_suffix(".csv"), index=False)
    lines = ["| " + " | ".join(LABELS) + " |", "|---|---:|---:|---:|---:|---:|"]
    lines += ["| " + " | ".join(r) + " |" for r in data]
    title = ("Kestrel H100" if d == "kestrel" else "Alibaba Spot A100") + " · " + str(n)
    root.with_suffix(".md").write_text("## " + title + "\n\n" + "\n".join(lines) + "\n")
    bs = chr(92)

    def tex(v):
        return (
            v.replace("·", "--")
            .replace("±", r"$\pm$")
            .replace("%", r"\%")
            .replace("↑", r"$\uparrow$")
            .replace("↓", r"$\downarrow$")
        )

    dst = (
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{"
            + tex(title)
            + r". Scenario B, 75\% target, mean $\pm$ sample standard deviation across five seeds. Profit per DC in AUD.}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{lrrrrr}",
            r"\toprule",
            tex(" & ".join(LABELS)) + 2 * bs,
            r"\midrule",
        ]
        + [tex(" & ".join(row)) + 2 * bs for row in data]
        + [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    )
    root.with_suffix(".tex").write_text("\n".join(dst) + "\n")


def stats(df, group, cols):
    g = df.groupby(group, dropna=False)
    m = g[cols].mean()
    sd = g[cols].std()
    h = sd * t.ppf(0.975, g.size().iloc[0] - 1) / np.sqrt(g.size().iloc[0])
    return pd.concat(
        [
            m.add_suffix("_mean"),
            sd.add_suffix("_sd"),
            (m - h).add_suffix("_lo"),
            (m + h).add_suffix("_hi"),
        ],
        axis=1,
    ).reset_index()


def compare(args):
    d, share, tar, seed, m0, m1, root0, root1 = args
    paths = Path(root0), Path(root1)
    a, b = [np.load(p / "hourly.npz") for p in paths]
    i, j = [pd.read_parquet(p / "jobs.parquet") for p in paths]
    assert np.array_equal(i.id, j.id) and np.array_equal(i.owner, j.owner) and np.allclose(i.due, j.due)
    chg = lambda k: (i[k].fillna(-1) != j[k].fillna(-1)).sum()
    result = dict(
        dataset=d,
        shares=share,
        target=tar,
        seed=seed,
        ref=m0,
        alternative=m1,
        changed_place=chg("executor"),
        changed_time=chg("start"),
        changed_delivery=chg("on_time"),
    )
    for col in ["actual", "x", "lam", "actual_rate", "actual_flow", "busy"]:
        delta = abs(a[col] - b[col])
        result["max_" + col] = delta.max()
        result["mean_" + col] = delta.mean()
        result["count_" + col] = (delta > 1e-8).sum()
    return result


def all_tables():
    main = pd.read_csv("results/main.csv")
    focus = main[(main.shares == "B") & (main.target == 0.75)].copy()
    br = pd.read_csv("results/bridge.csv")
    v = pd.concat([focus, br], ignore_index=True)
    v.to_csv(T / "per_seed.csv", index=False)
    fields = [
        x for x in main.select_dtypes("number") if x not in ["seed", "grid", "target", "active", "scale"]
    ]
    stats(main, ["dataset", "grid", "shares", "target", "method"], fields).to_csv(
        T / "all.csv", index=False
    )
    jobs = []
    for dataset in ["kestrel", "alibaba"]:
        for n, methods in [("IEEE30", M30), ("IEEE33", M33), ("shared33", ["Local30on33", "ND"])]:
            table(v, dataset, n, methods)
        for seed in range(101, 106):
            s = scenario(dataset, seed, "B", 0.75)
            feasible = (s.arr + s.runtime <= s.due) & (s.arr + s.runtime <= s.T)
            jobs.append(
                dict(
                    dataset=dataset,
                    seed=seed,
                    instant_upper=100 * s.runtime[feasible].sum() / s.runtime.sum(),
                    count_upper=100 * feasible.mean(),
                    long_share=100 * s.runtime[s.runtime > 24].sum() / s.runtime.sum(),
                    over24h=(s.runtime > 24).sum(),
                    deadline_ceiling=100 * s.runtime[s.arr + s.runtime <= s.due].sum() / s.runtime.sum(),
                )
            )
    pd.DataFrame(jobs).to_csv(T / "upper_bound.csv", index=False)
    cs = []
    for r in pd.concat([main, br]).itertuples():
        c = pd.read_csv(Path(r.path) / "centers.csv")
        cs.append(
            c.assign(
                dataset=r.dataset,
                seed=r.seed,
                shares=r.shares,
                target=r.target,
                method=r.method,
                grid=r.grid,
            )
        )
    centers = pd.concat(cs, ignore_index=True)
    centers.to_csv(T / "centers.csv", index=False)
    stats(centers, ["dataset", "shares", "target", "method", "dc"], list(c)[1:]).to_csv(
        T / "centers_summary.csv", index=False
    )
    comp = []
    for key, grp in pd.concat([main, br]).groupby(["dataset", "shares", "target", "seed"]):
        z = grp.set_index("method")
        for left, right in [
            ("S1", "S2"),
            ("S1", "S3"),
            ("S1", "S4"),
            ("S2", "S4"),
            ("S3", "S4"),
            ("S4", "Central30"),
            ("Fixed", "ND"),
            ("Taking", "ND"),
            ("Unaware", "ND"),
            ("ND", "Social"),
            ("Local30on33", "ND"),
        ]:
            if left in z.index:
                comp.append(
                    (
                        (*key, left, right, z.loc[left, "path"], z.loc[right, "path"]),
                        z.loc[right, fields] - z.loc[left, fields],
                    )
                )
    with ProcessPoolExecutor(max_workers=12) as pool:
        changes = pd.DataFrame(pool.map(compare, [x[0] for x in comp], chunksize=5))
    for k in fields:
        changes["delta_" + k] = [x[1][k] for x in comp]
    changes.to_csv(T / "paired.csv", index=False)
    stats(
        changes,
        ["dataset", "shares", "target", "ref", "alternative"],
        [x for x in changes if x.startswith(("delta_", "max_", "mean_", "changed_"))],
    ).to_csv(T / "paired_ci.csv", index=False)
    replay = pd.read_csv("results/replay.csv")
    replay[["code", "action", "others"]] = (
        replay.path.str.rsplit("/", n=1).str[-1].str.split("_", expand=True)
    )
    replay["action"] = replay.action.astype(float)
    rep = stats(
        replay,
        ["dataset", "method", "others", "action"],
        ["profit_1", "profit_2", "profit_3", "profit_4", "traded", "coverage"],
    )
    rep["regret"] = (
        rep.groupby(["dataset", "method", "others"]).profit_1_mean.transform("max") - rep.profit_1_mean
    )
    rep["best"] = rep.regret.abs() < 1e-6
    rep.to_csv(T / "replay.csv", index=False)
    for k in ("power", "weights", "scale"):
        z = pd.read_csv("results/" + k + ".csv")
        if k == "scale":
            # No interpretable market-clearing price if the network loop fails.
            z.loc[
                z.failed_days > 0,
                [
                    "cost",
                    "profit",
                    "electricity",
                    "price_std",
                    "price_effect",
                    "profit_1",
                    "profit_2",
                    "profit_3",
                    "profit_4",
                ],
            ] = np.nan
        stats(z, ["dataset", "active", "scale", "method"], fields).to_csv(T / (k + ".csv"), index=False)
    x = pd.read_csv("results/initial/main.csv")
    x.merge(main, on=["seed", "dataset", "method", "shares", "target"], suffixes=("_first", "_final"))[
        [
            "seed",
            "dataset",
            "method",
            "shares",
            "target",
            "failed_days_first",
            "failed_days_final",
            "profit_first",
            "profit_final",
            "coverage_first",
            "coverage_final",
        ]
    ].to_csv(T / "iterations_recheck.csv", index=False)


if __name__ == "__main__":
    all_tables()
