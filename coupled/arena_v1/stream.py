"""Read an existing workload. Only individual released Job records enter agent views."""
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import math

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
INPUT = HERE.parent / "inputs"
MODEL = json.loads((HERE.parent / "configs/model.json").read_text())
DEFAULT = json.loads((HERE / "scenario.json").read_text())
DATASETS = {"kestrel": "H100", "alibaba": "A100-SXM4-80GB"}
COLUMNS = ("job_id", "arrival_time", "gpu_type", "gpu_count", "forecast", "actual_runtime")


@dataclass(frozen=True, slots=True)
class Job:
    """Private customer contract at release. Project only public fields for invitations."""
    id: str
    owner: int
    arrival: float
    gpu_type: str
    gpu: int
    est: float
    earliest: float
    due: float
    hard: float
    revenue: float
    penalty_rate: float
    termination: float
    input_gb: float
    output_gb: float
    mobile: bool


def _settings(overrides):
    unknown = set(overrides) - (DEFAULT.keys() | {"migration_fraction", "data_GB"})
    if unknown:
        raise ValueError(f"Unknown scenario fields: {sorted(unknown)}")
    settings = {"migration_fraction": MODEL["migration_fraction"], "data_GB": MODEL["data_GB"],
                **DEFAULT, **overrides}
    for k in ("rate_aud_per_gpu_hour", "grace_hours", "target"):
        if not math.isfinite(settings[k]) or settings[k] <= 0:
            raise ValueError(f"Expected positive {k}")
    for k in ("slack_hours", "rotation_hours", "termination_fraction", "late_cap_fraction"):
        if not math.isfinite(settings[k]) or settings[k] < 0:
            raise ValueError(f"Expected nonnegative {k}")
    if settings["termination_fraction"] < settings["late_cap_fraction"]:
        raise ValueError("A termination may not cost less than the largest delay penalty")
    for k in ("output_fraction", "migration_fraction"):
        if not 0 <= settings[k] <= 1:
            raise ValueError(f"Expected {k} between zero and one")
    low, high = settings["data_GB"]
    if not 0 <= low <= high < math.inf:
        raise ValueError("Expected ordered nonnegative transfer sizes")
    shares = np.array(settings["shares"], dtype=float)
    if shares.shape != (4,) or (shares < 0).any() or not np.isclose(shares.sum(), 1.):
        raise ValueError("shares must be four probabilities summing to 1")
    return settings


def _capacity(stat, settings):
    if settings["caps"] is not None:
        values = np.asarray(settings["caps"], dtype=float)
        if values.shape != (4,) or not np.all(np.isfinite(values) & (values == np.floor(values))):
            raise ValueError("caps must be a list of four integer card counts")
        cap = values.astype(int)
    else:
        n = round(stat["mean"] / settings["target"])
        allocation = n * np.array(MODEL["capacity_weights"])
        cap = allocation.astype(int)
        cap[np.argsort(cap-allocation)[:n-cap.sum()]] += 1
    if cap.min() <= 0:
        raise ValueError("Each data center must have positive capacity")
    return cap


def _contract(job_id, owner, arrival, gpu_type, gpu, est, gb, mobile, settings):
    """No runtime, execution plan, future workload, power price, or legacy terms here."""
    revenue = settings["rate_aud_per_gpu_hour"] * gpu * est
    due = arrival + est + settings["slack_hours"]
    hard = due + settings["grace_hours"]
    slope = revenue * settings["late_cap_fraction"] / (hard - due)
    termination = max(revenue * settings["termination_fraction"], slope * (hard - due))
    output = settings["output_fraction"] * gb
    return Job(job_id, owner, arrival, gpu_type, gpu, est, arrival, due, hard, revenue,
               slope, termination, gb-output, output, mobile)


def load(dataset, seed=101, hours=168, offset=0, tail=48, overrides=None):
    """Half-open arrival window in hours. Return environment-only scenario (not a view)."""
    if dataset not in DATASETS:
        raise ValueError(f"Expected one of {tuple(DATASETS)}")
    for v in (seed, offset, hours, tail):
        if not isinstance(v, (int, np.integer)) or v < 0:
            raise ValueError("Seed, offset, arrival window and tail must be nonnegative integers")
    seed, offset, hours, tail = map(int, (seed, offset, hours, tail))
    cfg = _settings(overrides or {})
    hw = MODEL[dataset]
    stat = json.loads((INPUT / f"{dataset}_stats.json").read_text())
    if hours == 0 or offset+hours > stat["hours"]:
        raise ValueError("Requested arrival window is outside the trace")
    f = INPUT / f"{dataset}_{cfg['source_seed']}.parquet"
    j = pd.read_parquet(f, columns=list(COLUMNS))
    if (len(j) != stat["count"] or j.isna().any().any() or not j.job_id.is_unique
            or not j.arrival_time.is_monotonic_increasing
            or not j.gpu_type.eq(DATASETS[dataset]).all() or not j.gpu_count.eq(1).all()
            or j.forecast.min() <= 0 or j.actual_runtime.min() <= 0):
        raise ValueError(f"Invalid frozen trace {f}")
    arrival = (j.arrival_time.to_numpy()+hw["offset_s"])/3600
    # Full-cohort draws keep every order reproducible under a different window.
    rng = np.random.default_rng(seed+MODEL["owner_seed_offset"])
    shares = np.array(cfg["shares"], dtype=float)
    bounds = (shares/shares.sum()*100).cumsum()
    bounds[-1] = 100.
    owner = np.searchsorted(bounds, rng.random(len(j))*100, side="right")
    if cfg["rotation_hours"]:
        owner = (owner + (arrival // cfg["rotation_hours"]).astype(int)) % 4
    mobile = rng.random(len(j)) < cfg["migration_fraction"]
    gb = rng.uniform(*cfg["data_GB"], len(j))
    lo, hi = np.searchsorted(arrival, [offset, offset+hours])
    ids = j.job_id.astype(str).to_numpy()
    pred = j.forecast.to_numpy()/3600
    values = j.actual_runtime.to_numpy()/3600
    kind = DATASETS[dataset]
    jobs = tuple(_contract(str(ids[i]), int(owner[i]), float(arrival[i]-offset), kind, 1,
                           float(pred[i]), float(gb[i]), bool(mobile[i]), cfg)
                 for i in range(lo, hi))
    actual = {str(ids[i]): float(values[i]) for i in range(lo, hi)}
    cap = _capacity(stat, cfg)
    pue = np.array(MODEL["pue"])
    idle = cap * (hw["idle_gpu_kW"]+MODEL["it_per_card_kW"]) * pue / 1000
    beta = (hw["tdp_kW"]*MODEL["active_tdp"]-hw["idle_gpu_kW"]) * pue / 1000
    if np.min(beta) <= 0:
        raise ValueError("Expected strictly positive busy-card power increment")
    T = hours+tail
    market = pd.read_csv(INPUT/"aemo.csv", usecols=["hour","TOTALDEMAND","RRP"]).iloc[offset:offset+T]
    times = pd.date_range("2025-01-01", periods=offset+T, freq="h")[offset:]
    if (len(market) != T or not np.isfinite(market[["TOTALDEMAND","RRP"]]).all().all()
            or not np.array_equal(pd.to_datetime(market.hour), times)):
        raise ValueError("Missing or misaligned NSW1 hours")
    meta = dict(dataset=dataset, seed=seed, hours=hours, offset=offset, tail=tail,
                source=f.name, sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                raw_count=stat["raw"], source_count=stat["count"], window_count=len(jobs),
                gpu_type=kind, cap=cap.tolist(), idle_mw=idle.tolist(), beta_mw=beta.tolist(),
                pue=pue.tolist(), owner_counts=np.bincount(owner[lo:hi], minlength=4).tolist(),
                settings=cfg, aemo_start=market.hour.iloc[0], aemo_end=market.hour.iloc[-1])
    return SimpleNamespace(jobs=jobs, actual=actual, cap=cap, idle=idle, beta=beta, gpu_type=kind,
                           demand=market.TOTALDEMAND.to_numpy(), rrp=market.RRP.to_numpy(), T=T, meta=meta)
