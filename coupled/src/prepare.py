"""Read-only import of prior contracts, MMS archives and author case."""

import hashlib
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

C = json.load(open("configs/model.json"))


def sha(f):
    with open(f, "rb") as b:
        return hashlib.file_digest(b, "sha256").hexdigest()


def grid():
    # extracted using PyMuPDF
    assert (
        hashlib.md5(Path("sources/appendix.pdf").read_bytes()).hexdigest()
        == "6d6f800c6b10718965aac65372fe8367"
    )
    s = [""] + Path("sources/appendix.txt").read_text().splitlines()

    # Find by table headings to tolerate changes of PDF whitespace.
    def nums(start, end):
        import re

        return [
            float(x) for x in s[s.index(start) + 1 : s.index(end)] if re.fullmatch(r"\d+(\.\d+)?", x)
        ]

    r = nums(
        "Table 3: Branch Parameters (IEEE 33-Bus, 32 branches)",
        "Table 4: Branch Power Capacity Limits (IEEE 33-Bus)",
    )
    r = np.delete(r, 95).reshape(32, 5)
    assert (r[:, 0] == np.arange(1, 33)).all()

    def pairs(a, b, n):
        x = nums(
            next(v for v in s if v.startswith("Table " + str(a) + ":")),
            next(v for v in s if v.startswith("Table " + str(b) + ":")),
        )[: n * 2]
        return [v for _, v in sorted(zip(x[::2], x[1::2]))]

    obj = dict(
        branch=r.tolist(),
        MW=pairs(4, 5, 32),
        base_kW=pairs(5, 6, 24),
        pct=pairs(6, 7, 33),
        price=pairs(7, 8, 24),
        kV=12.66,
        vlim=[0.95, 1.05],
    )
    print(obj["MW"], sum(obj["pct"]), obj["price"])
    json.dump(obj, open("configs/ieee33.json", "w"), indent=1)


def aemo():
    root = Path(os.environ.get("AEMO_ROOT", "../../AEMO/data/raw/aemo"))
    hashes = {}

    def read(key, month, cols, period=False):
        f = next(
            (root / ("bid_periods/2025/04" if period else "2025")).glob(
                "*#" + key + "#*#2025%02d*zip" % month
            )
        )
        hashes[f.name] = sha(f)
        with zipfile.ZipFile(f) as z, z.open(z.namelist()[0]) as b:
            return pd.read_csv(
                b,
                skiprows=1,
                encoding="latin1",
                usecols=cols.split(),
                nrows=150000 if period else None,
                low_memory=False,
            )

    values = []
    for key, cols in [
        ("DISPATCHPRICE", "RRP"),
        ("DISPATCHREGIONSUM", "TOTALDEMAND AVAILABLEGENERATION"),
        ("DISPATCHINTERCONNECTORRES", "MWFLOW IMPORTLIMIT EXPORTLIMIT"),
    ]:
        inter = "INTER" in key
        name = "INTERCONNECTORID" if inter else "REGIONID"
        f = pd.concat(
            [read(key, m, "SETTLEMENTDATE RUNNO " + name + " INTERVENTION " + cols) for m in range(1, 7)]
        )
        f = f.loc[(f.RUNNO == 1) & (f.INTERVENTION == 0)].copy()
        f["hour"] = (pd.to_datetime(f.SETTLEMENTDATE) - pd.Timedelta(minutes=5)).dt.floor("h")
        if inter:
            f.groupby(["hour", name])[cols.split()].mean().to_parquet("inputs/interconnectors.parquet")
        else:
            f = f[f.REGIONID == C["region"]]
            assert f.groupby("hour").size().eq(12).all()
            values.append(f.groupby("hour")[cols.split()].mean())
    h = pd.concat(values, axis=1)
    print(h.describe(), h.index[[0, -1]])
    assert (
        h.index.equals(pd.date_range("2025-01-01", "2025-06-30 23:00", freq="h"))
        and not h.isna().any().any()
    )
    h.to_csv("inputs/aemo.csv")
    for key, m, cols in [("BIDDAYOFFER_D", 1, "PRICEBAND"), ("BIDPEROFFER_D", 4, "MAXAVAIL BANDAVAIL")]:
        f = read(
            key,
            m,
            "SETTLEMENTDATE DUID BIDTYPE DIRECTION OFFERDATE VERSIONNO "
            + ("MAXAVAIL INTERVAL_DATETIME " if m == 4 else "")
            + " ".join(cols.split()[-1] + str(i) for i in range(1, 11)),
            m == 4,
        )
        f[f.BIDTYPE == "ENERGY"].to_parquet("inputs/" + key + ".parquet", index=False)
    json.dump(hashes, open("inputs/aemo_hashes.json", "w"), indent=2)


def jobs():
    raw = Path("../data/raw")
    n = pd.read_csv(raw / "node_info_df.csv")
    n[n.gpu_model == "A100-SXM4-80GB"].groupby(["gpu_capacity_num", "cpu_num"]).size().to_csv(
        "inputs/nodes.csv"
    )
    hashes = {}
    for d, src in [("alibaba", "job_info_df.csv"), ("kestrel", "01_Kestrel_GPU_202501.csv")]:
        f = pd.read_csv(raw / src)
        nraw = len(f)
        if d == "alibaba":
            f = f[
                (f.job_type.str.lower() == "spot")
                & (f.gpu_model == "A100-SXM4-80GB")
                & (f.gpu_request == 1)
                & (f.worker_num == 1)
            ]
            a = f.submit_time.to_numpy()
            r = f.duration.to_numpy()
        else:
            f = f[(f.partition == "gpu-h100") & (f.gpu_req == 1) & (f.nodes_req == 1)]
            a = pd.to_datetime(f.submit_utc).astype("int64").to_numpy() // 10**9
            r = f.runtime_s.to_numpy()
            print("offset", a.min() - pd.Timestamp("2025-01-01 07:00Z").timestamp())
        hashes[src] = sha(raw / src)
        for seed in C["seeds"]:
            p = Path(f"../results/five_metrics/{d}/inputs/{seed}.parquet")
            j = pd.read_parquet(p)
            hashes[str(p)] = sha(p)
            assert len(f) == len(j) and j.job_id.is_unique and j.gpu_count.eq(1).all()
            assert sorted(zip(a - a.min(), r)) == sorted(zip(j.arrival_time, j.actual_runtime))
            j.to_parquet(f"inputs/{d}_{seed}.parquet", index=False, compression="zstd")
        h = C[d]["days"] * 24
        t = (a - a.min() + C[d]["offset_s"]) / 3600
        assert t.max() < h
        b = np.r_[t, t + r / 3600, 0, h]
        k = b.argsort()
        level = np.cumsum(np.r_[np.ones(len(t)), -np.ones(len(t)), 0, 0][k])[:-1]
        w = np.diff(b[k].clip(0, h))
        hist = np.bincount(level.astype(int), weights=w)
        summary = dict(
            raw=nraw,
            count=len(r),
            hours=h,
            gpuh=r.sum() / 3600,
            mean=r.sum() / 3600 / h,
            peak=int(np.max(level[w > 0])),
            quantile_concurrency=np.searchsorted(
                hist.cumsum(), np.array([0.50, 0.90, 0.95]) * h
            ).tolist(),
            jobs_per_hour=len(f) / h,
            duration_hours=np.quantile(r / 3600, [0, 0.5, 0.9, 0.95, 0.99, 1]).tolist(),
        )
        print(d, summary)
        json.dump(summary, open("inputs/" + d + "_stats.json", "w"), indent=1)
        pd.DataFrame(
            dict(
                hour=np.arange(h),
                arrivals=np.bincount(t.astype(int), minlength=h),
                gpuh_arrived=np.bincount(t.astype(int), weights=r / 3600, minlength=h),
            )
        ).to_csv("inputs/" + d + "_hour.csv", index=False)
    json.dump(hashes, open("inputs/contracts_sha256.json", "w"), indent=1)


if __name__ == "__main__":
    import sys

    for step in sys.argv[1:] or ["grid", "jobs", "aemo"]:
        globals()[step]()
