"""Build paired Arena-D workloads from frozen release fields, never from past allocations.
Run from coupled with python benchmark_v2/prepare.py.
"""

from pathlib import Path
import hashlib
import json
import math
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "inputs"
ARENA = ROOT.parent / "arena_data_v3"
DATA = ARENA / "data"
STAGES = ROOT.parent / "arena_stages"
CAL = ROOT.parent / "arena_v2"
sys.path[:0] = [str(CAL), str(STAGES)]
from predict import rolling_predict, CFG
from calibrate import candidates

del sys.path[:2]


def read(path):
    return json.loads(path.read_text())


CONF = read(ROOT / "config.json")
ARM = read(ARENA / "config.json")
SERV = read(STAGES / "configs/services.json")
SEL = read(CAL / "calibration/selection.json")
MODEL = read(ROOT.parent / "configs/model.json")
WARM = CONF["warm"]
H = CONF["hours"]
HIST = 168
LO, HI = 300, 86400
DELAY = CFG["report_delay_s"]
TARGET = CONF["target"]
WARM_STREAM = 227720
FIELDS = "job_id arrival owner est reserve contract actual due hard customer delay_penalty_rate termination_penalty input_data_size output_data_size transferable tier".split()
IMPORTED = [k for k in FIELDS if k not in ("owner", "transferable")]
assert (
    CONF["arm"] == "D"
    and ARM["seeds"] == CONF["seeds"]
    and ARM["windows"] == CONF["windows"]
)
assert SERV == read(ROOT / "configs/services.json")
assert np.allclose(CONF["owners"], np.array(MODEL["shares"]["B"]) / 100)
assert CONF["mobility"] == MODEL["migration_fraction"]
assert ARM["warm"] == WARM and H == ARM["h"] and DELAY == 86400
assert (LO, HI) == (ARM["arms"]["D"]["min"], ARM["arms"]["D"]["max"])
assert ARM["arms"]["D"]["time"] == "uniform"


def calibration(ds, off, f):
    # Aligned on original clock before D shuffling. Even the latest possible D report is visible
    # before simulation begins, including warm-up. Do not calibrate against the evaluated week.
    end = off - WARM - (HI + DELAY) // 3600
    begin = end - HIST
    query = f[
        f.keep_5m_24h & (f.original_s >= begin * 3600) & (f.original_s < end * 3600)
    ]
    assert (
        begin >= 0
        and len(query) > 0
        and (query.original_s + query.duration_s + DELAY < (off - WARM) * 3600).all()
    )
    h = query.duration_s.sum() / 3600.0
    n = max(4, math.ceil(h / HIST / TARGET))
    test = f[
        f.keep_5m_24h & (f.original_s >= off * 3600) & (f.original_s < (off + H) * 3600)
    ]
    warm = f[
        f.keep_5m_24h
        & (f.original_s >= (off - WARM) * 3600)
        & (f.original_s < off * 3600)
    ]
    assert not set(query.job_id) & set(test.job_id) and not set(query.job_id) & set(
        warm.job_id
    )
    return dict(
        dataset=ds,
        offset=off,
        gpu_total=n,
        calibration_h=h,
        jobs=len(test),
        calibration_begin=begin,
        calibration_end=end,
        calibration_n=len(query),
        warm_n=len(warm),
        target_load=TARGET,
    )


def checked_source(ds):
    f = pd.read_parquet(DATA / f"{ds}_full.parquet")
    x = pd.read_parquet(DATA / f"{ds}_source.parquet")
    assert f.job_id.is_unique and x.job_id.equals(f.job_id)
    assert (
        f.original_s.equals(x.t)
        and f.duration_s.equals(x.y)
        and f.gpu_count.eq(1).all()
    )
    assert f.keep_5m_24h.equals(f.duration_s.between(LO, HI))
    assert (
        x.t.is_monotonic_increasing
        and len(x) == {"kestrel": 9868, "alibaba": 14514}[ds]
    )
    return f, x


def windows():
    OUT.mkdir(exist_ok=True)
    cases = {ds: checked_source(ds) for ds in ARM["windows"]}
    rows = [
        calibration(ds, o, cases[ds][0])
        for ds, offs in ARM["windows"].items()
        for o in offs
    ]
    pd.DataFrame(rows).to_csv(OUT / "windows.csv", index=False)
    return cases, rows


def snapshot(ds, off, x, ids):
    """Run the same preselected conditional/KNN estimators on prior reference reports.
    No true label or time of a query appears in the batch; all reports are earlier than off.
    """
    now = off * 3600
    preceding = x[x.t < now]
    published = preceding.t + preceding.y + DELAY
    h = preceding.loc[published < now].copy()
    assert (h.t < now).all() and not set(h.job_id) & set(ids)
    query = x.loc[x.job_id.isin(ids), ["job_id", "cpu", "grp", "req"]].assign(
        t=now, y=1
    )
    assert len(query) > 0 and len(query) == len(ids)
    batch = pd.concat([h, query], ignore_index=True)
    pred = rolling_predict(batch, ds, resets=[]).tail(len(query)).reset_index(drop=True)
    assert pred.reports.eq(min(len(h), CFG["history_size"])).all()
    pts, res = candidates(pred)
    assert SEL[ds]["freeze"] <= off and SEL[ds]["validation"][1] <= SEL[ds]["freeze"]
    sel = SEL[ds]["selected"]
    q = pred[["job_id", "q50", "q85", "reports"]].copy()
    q["est"] = pts[sel["est"]]
    q["reserve"] = np.maximum(q.est, res[sel["reserve"]])
    return q, dict(
        dataset=ds,
        cutoff_h=off,
        available=len(h),
        used=int(pred.reports.iloc[0]),
        last_publication_h=published.loc[h.index].max() / 3600,
        prior_freeze=SEL[ds]["freeze"],
        est_method=sel["est"],
        reserve_method=sel["reserve"],
        queries=len(q),
    )


def random_fields(f, seed):
    # The same sequence as stream.load, without reassigning owners by business profiles.
    g = np.random.default_rng(seed + MODEL["owner_seed_offset"])
    own = np.searchsorted(
        np.cumsum(MODEL["shares"]["B"]), g.random(len(f)) * 100, side="right"
    )
    mobile = g.random(len(f)) < MODEL["migration_fraction"]
    gb = g.uniform(*MODEL["data_GB"], len(f))
    return pd.DataFrame(
        dict(
            job_id=f.job_id,
            owner=own,
            transferable=mobile,
            input_data_size=gb - 0.1 * gb,
            output_data_size=0.1 * gb,
        )
    )


def contract(s, f, seed, arrival):
    r = (
        f[["job_id", "duration_s"]]
        .reset_index(drop=True)
        .merge(s, on="job_id", validate="one_to_one")
    )
    assert len(r) == len(f) and np.array_equal(f.job_id, r.job_id)
    r["actual"] = r.duration_s / 3600.0
    r["arrival"] = np.asarray(arrival)
    # Tier is drawn by independent per-job stream; no timing, owner or outcome dependence.
    u = [
        np.random.default_rng([seed, SERV["class_stream"], int(j)]).random()
        for j in r.job_id
    ]
    idx = np.searchsorted(np.cumsum(SERV["prob"]), u)
    get = lambda k: np.asarray(SERV[k])[idx]
    quantum = SERV["billing_quantum_h"]
    r["contract"] = np.ceil((r.q50 + r.q85) / 2 / quantum) * quantum
    r["tier"] = get("names")
    r["customer"] = r.contract * SERV["base_aud_per_h"] * get("price")
    r["due"] = r.arrival + r.contract + get("wait")
    r["hard"] = r.due + get("grace")
    r["delay_penalty_rate"] = r.customer * get("late") / get("grace")
    r["termination_penalty"] = r.customer * get("termination")
    return r


def assemble(ds, off, seed, f, warm, test, qw, qt):
    # Align the independent one-day warm-up exactly to the original day to keep
    # prehistory and the new release cohort disjoint. Spread on its own one-day clock.
    rnd = np.random.default_rng([WARM_STREAM, seed, int(ds == "alibaba"), off])
    grid = np.floor(
        (np.arange(len(warm)) + rnd.random(len(warm))) * (WARM * 3600 / len(warm))
    )
    w = contract(qw, warm, seed, rnd.permutation(grid) / 3600 - WARM)
    t = contract(qt, test, seed, test["uniform_s_" + str(seed)] / 3600 - off)
    assert w.arrival.between(-WARM, 0, inclusive="left").all()
    assert t.arrival.between(0, H, inclusive="left").all()
    full = pd.concat([w, t], ignore_index=True).merge(
        random_fields(f, seed), on="job_id", validate="one_to_one"
    )
    # Read specifically whitelisted initial release fields; no execution or pricing fields.
    p = ARENA / "runs" / "D" / f"{ds}_{off}" / str(seed) / "jobs.parquet"
    archived = pd.read_parquet(p, columns=IMPORTED).query("arrival>=@WARM").copy()
    archived[["arrival", "due", "hard"]] -= WARM
    ref = archived.set_index("job_id").sort_index()
    check = full.loc[full.arrival >= 0, IMPORTED].set_index("job_id").sort_index()
    pd.testing.assert_frame_equal(ref, check, atol=1.0e-8, rtol=0.0, check_dtype=False)
    # Copy the frozen release values after an independent reconstruction check.
    o = full.set_index("job_id")
    o.loc[ref.index, ref.columns] = ref
    jobs = (
        o.reset_index()[FIELDS]
        .sort_values(["arrival", "job_id"])
        .reset_index(drop=True)
    )
    assert jobs.job_id.is_unique and len(jobs) == len(warm) + len(test)
    assert not jobs.isna().any().any() and (jobs.reserve >= jobs.est).all()
    assert (jobs.arrival < jobs.due).all() and (jobs.due < jobs.hard).all()
    assert (
        jobs.termination_penalty + 1.0e-8
        >= (jobs.hard - jobs.due) * jobs.delay_penalty_rate
    ).all()
    assert (jobs.actual * 3600).between(LO - 1e-8, HI + 1e-8).all()
    assert jobs.owner.between(0, 3).all() and jobs.hard.max() <= H + CONF["tail"]
    dst = OUT / f"{ds}_{off}_{seed}.parquet"
    tmp = dst.with_suffix(".tmp")
    jobs.to_parquet(tmp, index=False)
    tmp.replace(dst)
    return jobs


def prepare():
    cases, rows = windows()
    entries = []
    reports = []
    for cfg in rows:
        ds, off = cfg["dataset"], cfg["offset"]
        f, x = cases[ds]
        source = f[f.keep_5m_24h]
        pre = source[source.original_s.between((off - WARM) * 3600, off * 3600 - 1)]
        test = source[source.original_s.between(off * 3600, (off + H) * 3600 - 1)]
        qw, mw = snapshot(ds, off - WARM, x, pre.job_id)
        qt, mt = snapshot(ds, off, x, test.job_id)
        frozen = pd.read_parquet(DATA / f"{ds}_snapshot.parquet").query("offset==@off")
        a = (
            frozen[frozen.job_id.isin(test.job_id)]
            .drop(columns="offset")
            .set_index("job_id")
            .sort_index()
        )
        pd.testing.assert_frame_equal(
            a, qt.set_index("job_id").sort_index(), rtol=0, atol=1.0e-9
        )
        reports.extend(
            [
                dict(window=off, cohort="warm", **mw),
                dict(window=off, cohort="test", **mt),
            ]
        )
        for seed in ARM["seeds"]:
            jobs = assemble(ds, off, seed, f, pre, test, qw, qt)
            path = OUT / f"{ds}_{off}_{seed}.parquet"
            print(path.name, len(jobs), flush=True)
            for cohort, h in [
                ("warm", jobs[jobs.arrival < 0]),
                ("test", jobs[jobs.arrival >= 0]),
            ]:
                counts = np.bincount(h.owner, minlength=4)
                entries.append(
                    dict(
                        dataset=ds,
                        offset=off,
                        seed=seed,
                        cohort=cohort,
                        jobs=len(h),
                        max_est=h.est.max(),
                        max_reserve=h.reserve.max(),
                        max_contract=h.contract.max(),
                        est_over_24=int((h.est > 24).sum()),
                        reserve_over_24=int((h.reserve > 24).sum()),
                        contract_over_24=int((h.contract > 24).sum()),
                        max_hard=h.hard.max(),
                        reference_h=h.actual.sum(),
                        estimated_h=h.est.sum(),
                        reserved_h=h.reserve.sum(),
                        transferable_n=h.transferable.sum(),
                        dc1=counts[0],
                        dc2=counts[1],
                        dc3=counts[2],
                        dc4=counts[3],
                        fraction=h.actual.sum()
                        / (cfg["gpu_total"] * (H if cohort == "test" else WARM)),
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    )
                )
    pd.DataFrame(entries).to_csv(OUT / "cohorts.csv", index=False)
    pd.DataFrame(reports).to_csv(OUT / "historical_reports.csv", index=False)
    dependencies = [
        ARENA / "config.json",
        DATA / "sources.json",
        STAGES / "V2/pred_config.json",
        STAGES / "predict.py",
        STAGES / "configs/services.json",
        CAL / "calibration/selection.json",
        CAL / "calibrate.py",
        ROOT.parent / "configs/model.json",
        ROOT / "config.json",
    ]
    for ds in cases:
        dependencies.extend(
            DATA / f"{ds}_{postfix}.parquet"
            for postfix in ["source", "full", "snapshot"]
        )
        dependencies.extend(
            ARENA / "runs" / "D" / f"{ds}_{off}" / str(seed) / "jobs.parquet"
            for off in ARM["windows"][ds]
            for seed in ARM["seeds"]
        )
    (OUT / "provenance.sha256").write_text(
        "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT.parent)}\n"
            for p in dependencies
        )
    )


if __name__ == "__main__":
    prepare()
