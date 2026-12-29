"""Verify published trial aggregates. This script never reads a private workload."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1] / "coupled"
NOW = ROOT / "experiment_a"
OLD = ROOT / "arena_v6/paper_adaptations/results"
KEY = ["window", "method", "seed", "target"]


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-7, equal_nan=True)


def check_trials():
    cfg = json.loads((NOW / "config.json").read_text())
    read = lambda k: pd.read_csv(NOW / "results" / (k + ".csv"))
    sites, paths = read("centers"), read("paths")
    expected = pd.MultiIndex.from_product(
        [["Alibaba W1", "Alibaba W2", "Kestrel W1", "Kestrel W2"],
         sorted(cfg["arms"]), cfg["seeds"], range(1, 5)], names=KEY)
    paths = paths.set_index(KEY, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(paths.index, expected)
    assert len(sites) == 4 * len(paths)
    assert not sites.duplicated(KEY + ["dc"]).any() and set(sites.dc) == {1, 2, 3, 4}
    close(sites.profit, sites.revenue + sites.sold + sites.credit_in - sites.bought
          - sites.credit_out - sites.transfer - sites.auction - sites.fines - sites.electricity)
    close(sites.public_margin, sites.public_rev - sites.public_fine - sites.public_electricity)
    totals = sites.groupby(KEY).sum(numeric_only=True)
    pd.testing.assert_index_equal(totals.index, expected)
    close(totals.bought, totals.sold)
    close(totals.credit_in, totals.credit_out)
    focal = sites[sites.dc == sites.target].set_index(KEY).sort_index()
    pd.testing.assert_index_equal(focal.index, expected)
    close(focal.profit, paths.profit)
    close(paths.public_margin + paths.other_net, paths.profit)
    close((totals.profit - focal.profit) / 3, paths.rival_profit)
    close((sites.gpus * sites.gpu_util).groupby([sites[k] for k in KEY]).sum() / totals.gpus,
          paths.sys_gpu_util)
    cols = ["profit", "public_margin", "other_net", "sys_coverage", "sys_gpu_util", "wins"]
    seeds = paths[cols].groupby(level=KEY[:3]).mean()
    for name, groups in [("seeds", 3), ("means", 2)]:
        got = read(name).set_index(KEY[:groups], verify_integrity=True).sort_index()
        ref = seeds.groupby(level=KEY[:groups]).mean()
        pd.testing.assert_index_equal(ref.index, got.index)
        close(ref[cols].values, got[cols].values)
    ci = read("paired_ci").query("metric == 'profit'")
    assert len(ci) == 4 * (len(cfg["arms"])-1)
    assert not ci.duplicated(["window", "versus"]).any()
    for row in ci.itertuples():
        x = seeds.loc[row.window].profit
        d = x.loc["model"] - x.loc[row.versus]
        half = t.ppf(.975, len(d)-1) * d.sem()
        close([row.mean, row.low, row.high], [d.mean(), d.mean()-half, d.mean()+half])
    print(f"Experiment A: {len(paths)} paired paths, {len(sites)} center accounts, {len(ci)} profit intervals verified.")


def check_charts():
    folder = OLD / "round_charts/seven_methods"
    endpoints = pd.read_csv(folder / "endpoints_aud.csv").set_index("window")
    market = pd.read_csv(OLD / "summary/market_summary.csv").set_index(["window", "arm"])
    names = {"fp": "FP", "decstream": "MAS-DecStream + FP", "ewa": "EWA", "mahrl": "MAHRL",
             "park": "Park", "dron": "DRON-D3QN", "nfsp": "NFSP-D3QN"}
    for w in ["Kestrel W1", "Kestrel W2", "Alibaba W1", "Alibaba W2"]:
        rounds = pd.read_csv(folder / (w.replace(" ", "_") + "_seven.csv"))
        np.testing.assert_array_equal(rounds["round"], np.arange(len(rounds)))
        for arm, label in names.items():
            x = market.loc[(w, arm)]
            close(len(rounds)-1, x.public_n)
            close(rounds[label].iloc[-1], endpoints.loc[w, label])
            close(endpoints.loc[w, label], x.public_margin)
    print("V6: 4 windows × 7 public-margin curves reconcile with the market summaries.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Please run without -O.")
    check_trials()
    check_charts()
