"""Offline checks of the V3 transforms. No raw CSV, clearing or simulation required."""
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from daily import DAY
from make_data import C, DATA, blocks, select, snapshot, spread
from replay import construct


@pytest.mark.parametrize("arm,lo,hi", [
    ("C", 300, 86400), ("D", 300, 86400), ("G", 900, 86400),
    ("J", 300, 172800),
])
def test_duration_endpoints_in_seconds(arm, lo, hi):
    seconds = np.array([lo - 1, lo, lo + 1, hi - 1, hi, hi + 1])
    np.testing.assert_array_equal(select(seconds, C["arms"][arm]),
                                  [False, True, True, True, True, False])


@pytest.mark.parametrize("ds,size", [("kestrel", 9868), ("alibaba", 14514)])
def test_frozen_inputs_and_stratified_clock(ds, size):
    source = pd.read_parquet(DATA / f"{ds}_source.parquet")
    full = pd.read_parquet(DATA / f"{ds}_full.parquet")
    assert len(source) == size and source.job_id.is_unique
    np.testing.assert_array_equal(full.job_id, source.job_id)
    np.testing.assert_array_equal(full.duration_s, source.y)
    np.testing.assert_array_equal(full.original_s, source.t)
    assert full.gpu_count.eq(1).all()

    t = source.t.to_numpy()
    first = spread(t, ds, 101)
    np.testing.assert_array_equal(first, spread(t.copy(), ds, 101))
    assert np.any(first != spread(t, ds, 102))
    for seed in C["seeds"]:
        arrivals = spread(t, ds, seed)
        np.testing.assert_array_equal(arrivals, full[f"uniform_s_{seed}"])
        for start, stop in blocks(ds):
            lo, hi = start * 3600, stop * 3600
            subset = (lo <= t) & (t < hi)
            np.testing.assert_array_equal((lo <= arrivals) & (arrivals < hi), subset)
            n = int(subset.sum())
            if n:
                edges = np.linspace(lo, hi, n + 1)
                ordered = np.sort(arrivals[subset])
                assert (ordered >= np.floor(edges[:-1])).all()
                assert (ordered < edges[1:]).all()

    for name, mask in [("all", source.y > 0), ("5m_24h", source.y.between(300, 86400))]:
        exported = pd.read_parquet(DATA / f"{ds}_uniform_{name}.parquet")
        assert exported.arrival_s.is_monotonic_increasing
        assert exported.job_id.is_unique
        by_id = exported.set_index("job_id").sort_index()
        expected = source.loc[mask].assign(clock=first[mask]).set_index("job_id").sort_index()
        pd.testing.assert_index_equal(by_id.index, expected.index)
        np.testing.assert_array_equal(by_id.reference_runtime_s, expected.y)
        np.testing.assert_array_equal(by_id.arrival_s, expected.clock)
        assert (by_id.gpu_count * by_id.reference_runtime_s).sum() == expected.y.sum()


@pytest.mark.parametrize("ds", ["kestrel", "alibaba"])
def test_strict_past_reports_and_hidden_query_outcomes(ds):
    off = 48
    begin = off * 3600
    end = begin + C["h"] * 3600
    # Three reports would arrive one second before, exactly at and one second
    # after the snapshot. Test queries also cover the half-open window edges.
    t = begin - 24 * 3600 - 120
    rows = pd.DataFrame({
        "job_id": ["previous", "tie", "pending", "first", "last", "following"],
        "t": [t - 1, t, t + 1, begin, end - 1, end],
        "y": [120, 120, 120, 60, 3600, 900],
        "req": 172800 if ds == "kestrel" else np.inf,
        "cpu": 2, "grp": "demo",
    })
    before = snapshot(rows, ds, off)
    assert before.job_id.tolist() == ["first", "last"]
    assert before.reports.tolist() == [1, 1]
    assert not {"actual", "duration_s", "y", "original_s"}.intersection(before)
    changed = rows.copy()
    changed.loc[changed.t >= begin, "y"] = [172799, 1, 2]
    pd.testing.assert_frame_equal(before, snapshot(changed, ds, off))
    changed.loc[changed.job_id == "tie", "y"] -= 1
    assert snapshot(changed, ds, off).reports.tolist() == [2, 2]


@pytest.mark.parametrize("ds", ["kestrel", "alibaba"])
@pytest.mark.parametrize("tag,base", [("K", "B"), ("L", "D")])
def test_daily_stagger_keeps_owner_day_times_and_contract(ds, tag, base):
    assert DAY[tag]["base"] == base
    off = C["windows"][ds][0]
    original, shifted = [construct(a, ds, off, 101) for a in (base, tag)]
    assert original.w == shifted.w
    assert original.actual == shifted.actual
    w = original.w
    left, right = [[j for j in s.jobs if j.arrival >= w] for s in (original, shifted)]
    assert [j.arrival for j in left] == [j.arrival for j in right]
    def owner_days(jobs):
        return Counter((j.owner, int((j.arrival - w) // 24)) for j in jobs)
    assert owner_days(left) == owner_days(right)
    assert {j.id for j in left} == {j.id for j in right}
    prior = {j.id: j for j in left}
    assert len(prior) == len(left)
    assert any(prior[j.id].arrival != j.arrival for j in right)
    for j in right:
        old = prior[j.id]
        assert j.owner == old.owner and (old.arrival - w) // 24 == (j.arrival - w) // 24
        assert j.earliest == j.arrival
        assert (j.est, j.reserve, j.contract, j.tier, j.revenue, j.mobile) == (
            old.est, old.reserve, old.contract, old.tier, old.revenue, old.mobile)
        assert abs((j.due - j.arrival) - (old.due - old.arrival)) < 1e-9
        assert abs((j.hard - j.arrival) - (old.hard - old.arrival)) < 1e-9
