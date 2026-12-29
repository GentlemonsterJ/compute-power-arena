"""Input provenance checks. Never supplied to a running agent."""
from dataclasses import FrozenInstanceError
import json

import numpy as np
import pandas as pd
import pytest

from stream import COLUMNS, DEFAULT, HERE, INPUT, MODEL, load


@pytest.mark.parametrize("dataset,raw_count,count,total,cap", [
    ("kestrel",30004,9868,744,[30,28,26,23]),
    ("alibaba",466867,14514,3768,[7,7,6,5]),
])
def test_raw_trace_and_history(dataset, raw_count, count, total, cap):
    """Independently reconstruct delayed P85 without using old projection code."""
    raw = HERE.parent.parent / "data/raw"
    if dataset == "kestrel":
        r = pd.read_csv(raw / "01_Kestrel_GPU_202501.csv",
                        usecols=["sample_no","submit_utc","partition","gpu_req","nodes_req","req_limit_s","runtime_s"])
        assert len(r)==raw_count
        r = r[(r.partition=="gpu-h100") & (r.gpu_req==1) & (r.nodes_req==1)].copy()
        r["submit_time"] = pd.to_datetime(r.submit_utc, utc=True).astype("int64") // 10**9
        r = r.rename(columns={"sample_no":"job_id","runtime_s":"duration"})
    else:
        r = pd.read_csv(raw / "job_info_df.csv",
                        usecols=["job_name","gpu_model","job_type","gpu_request","worker_num","submit_time","duration"])
        assert len(r)==raw_count
        r = r[(r.job_type=="Spot") & (r.gpu_model=="A100-SXM4-80GB") &
              (r.gpu_request==1) & (r.worker_num==1)].rename(columns={"job_name":"job_id"})
    r = r.sort_values(["submit_time","job_id"]).reset_index(drop=True)
    assert len(r)==count
    r["submit_time"] -= r.submit_time.min()
    j = pd.read_parquet(INPUT/f"{dataset}_101.parquet")
    np.testing.assert_array_equal(r.job_id,j.job_id)
    np.testing.assert_array_equal(r.submit_time,j.arrival_time)
    np.testing.assert_array_equal(r.duration,j.actual_runtime)
    if dataset=="kestrel":
        np.testing.assert_array_equal(r.req_limit_s,j.requested_runtime)
    for other in MODEL["seeds"][1:]:
        f=pd.read_parquet(INPUT/f"{dataset}_{other}.parquet",columns=list(COLUMNS))
        pd.testing.assert_frame_equal(j[list(COLUMNS)], f)
    history=json.loads((HERE.parent/"configs/prior_gpu.json").read_text())["history"]
    pub=r.submit_time.to_numpy()+r.duration.to_numpy()+history["report_delay_s"]
    order=np.lexsort((r.duration.to_numpy(),pub))
    pub=pub[order]
    runtimes=r.duration.to_numpy()[order]
    left=np.searchsorted(pub,r.submit_time.to_numpy(),side="left")
    # One GPU type and one GPU per order throughout each trace.
    estimates={}
    for n in np.unique(left):
        a=runtimes[max(0,n-history["window"]):n]
        k=int((len(a)-1)*history["quantile"])
        estimates[n] = (history["default_s"] if n<history["min_samples"] else
                        min(history["max_s"],np.partition(a,k)[k]))
    candidate=np.array([estimates[n] for n in left])
    if dataset=="kestrel":
        candidate=np.minimum(candidate,r.req_limit_s)
    np.testing.assert_array_equal(candidate, j.forecast)
    s=load(dataset,hours=total)
    assert len(s.jobs)==len(s.actual)==count and s.cap.tolist()==cap
    assert all(j.termination >= j.penalty_rate*(j.hard-j.due) for j in s.jobs)
    assert not any(hasattr(j,"actual_runtime") or hasattr(j,"actual") for j in s.jobs)
    with pytest.raises(FrozenInstanceError):
        s.jobs[0].revenue=0.
    json.dumps(s.meta)


def test_prefix_ownership_and_timing():
    s=load("kestrel",101)
    assert len(s.jobs)==2133 and s.T==216
    assert s.meta["owner_counts"]==[868,636,440,189]
    assert s.jobs[0].arrival==9728/3600
    assert np.isclose(s.rrp[0],123.48162833333333)
    j=load("kestrel",101,hours=24,offset=24,tail=0)
    full=[i for i in s.jobs if 24<=i.arrival<48]
    assert len(full)==len(j.jobs)
    for a,b in zip(full,j.jobs):
        assert (a.id,a.owner,a.est,a.input_gb,a.mobile)==(b.id,b.owner,b.est,b.input_gb,b.mobile)
        assert np.isclose(a.hard-24,b.hard)
    np.testing.assert_array_equal(s.rrp[24:48],j.rrp)
    t=load("alibaba",101)
    assert len(t.jobs)==175 and t.meta["owner_counts"]==[81,49,34,11]


def test_contract_is_insensitive_to_realized_outcomes(monkeypatch):
    original=pd.read_parquet
    baseline=load("kestrel")
    def replaced(*args,**kwargs):
        j=original(*args,**kwargs)
        j["actual_runtime"]*=9
        return j
    monkeypatch.setattr(pd,"read_parquet",replaced)
    changed=load("kestrel")
    assert changed.jobs==baseline.jobs and changed.actual!=baseline.actual


def test_scenario_controls():
    d=load("kestrel",overrides={"rotation_hours":24,"shares":[1,0,0,0],"caps":[4,3,2,1]})
    assert all(j.owner==(int(j.arrival)//24)%4 for j in d.jobs)
    assert d.cap.tolist()==[4,3,2,1]
    assert load("kestrel",overrides={"target":.5}).cap.sum()==161
    for opt in ({"target":0},{"caps":[1.1,1,1,1]},{"shares":[0,0,0,0]},
                {"termination_fraction":.9},{"grace_hours":0},{"data_GB":[3,1]}):
        with pytest.raises(ValueError):
            load("alibaba",overrides=opt)
    with pytest.raises(ValueError):
        load("kestrel",offset=744)
    assert DEFAULT["source_seed"]==101
