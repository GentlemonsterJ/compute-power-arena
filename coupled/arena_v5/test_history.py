"""Check V5 historical visibility independently from simulation and settlement."""
import json
import numpy as np
import pandas as pd
import pytest

from arena_v4.inputs import CONF, SVC, SOURCES, _history, _source, load
from . import history as h


WINDOWS = [('kestrel', 288, 464, 1660), ('kestrel', 552, 55, 1604),
           ('alibaba', 1320, 54, 266), ('alibaba', 2160, 159, 1927)]


@pytest.mark.parametrize('dataset,raw,selected', [('kestrel', 30004, 9868), ('alibaba', 466867, 14514)])
def test_cycle_sources(dataset, raw, selected):
    assert SOURCES[dataset]['raw_count'] == raw
    assert len(_source(dataset)) == selected


@pytest.mark.parametrize('dataset,off,warm,n', WINDOWS)
def test_v4_task_identity_and_ex_ante_prior(dataset, off, warm, n):
    first = h.prepare(dataset, off, 101)
    assert len(first[first.arrival < 0]) == warm
    assert len(first[first.arrival >= 0]) == n
    for start, mask in [(off-24, first.arrival < 0), (off, first.arrival >= 0)]:
        hist = _history(dataset, start)
        assert not len(hist.index.intersection(first.job_id))
        assert hist.reported.max() < start*3600
        assert (first[mask].hist_last_h < start).all()
        assert (first[mask].hist_count >= 16).all()
    p = first[[f'hist_p{q}' for q in h.QUANTILES]].to_numpy()
    assert (np.diff(p, axis=1) >= 0).all()
    samples = np.array(first.samples_json.map(json.loads).to_list())
    assert samples.shape == (len(first), 21)
    assert ((samples > 0) & (samples <= 24)).all()
    assert (np.diff(samples, axis=1) >= 0).all()
    assert np.array_equal(samples[:,10], p[:,0])
    for seed in CONF['seeds']:
        frozen = load(dataset, off, seed)
        f = first if seed == 101 else h.prepare(dataset, off, seed)
        immutable = f.copy(deep=True)
        pd.testing.assert_frame_equal(f[frozen.columns], frozen, check_exact=True)
        # D seeds reshuffle the arrival clock. Alibaba uses that clock for
        # feature grouping, so condition the check on matching time blocks.
        a, b = (t.set_index('job_id').sort_index() for t in (f, first))
        assert a.index.equals(b.index)
        keep = (a.arrival < 0) == (b.arrival < 0)
        if dataset == 'alibaba':
            block = lambda t: np.rint(3600*(off+t.arrival)) % 86400 // 21600
            keep &= block(a) == block(b)
        assert keep.any()
        pd.testing.assert_frame_equal(a.loc[keep,h.COLUMNS], b.loc[keep,h.COLUMNS], check_exact=True)
        pd.testing.assert_frame_equal(h.apply(f, {'deadline_q':0}), f, check_exact=True)
        prev = f
        for q in (85, 90, 95):
            x = h.apply(f, {'deadline_q':q})
            pd.testing.assert_frame_equal(x[x.arrival < 0], f[f.arrival < 0], check_exact=True)
            assert (x.due >= prev.due).all()
            assert (x.hard >= prev.hard).all()
            np.testing.assert_allclose(x.hard - x.due, f.hard - f.due, atol=1e-12, rtol=0)
            stable = f.columns.difference(['due','hard'])
            pd.testing.assert_frame_equal(x[stable], f[stable], check_exact=True)
            t = f[f.arrival >= 0]
            wait = t.tier.map(dict(zip(SVC['names'], SVC['wait'])))
            np.testing.assert_allclose(x.loc[t.index,'due'],
                                       np.maximum(t.due, t.arrival + t[f'hist_p{q}'] + wait))
            prev = x
        pd.testing.assert_frame_equal(h.apply(prev, {'deadline_q':0}), f, check_exact=True)
        pd.testing.assert_frame_equal(f, immutable, check_exact=True)


def test_no_dependency_on_target_duration_or_other_queries(monkeypatch):
    ds, off, seed = 'kestrel', 288, 101
    a = h.prepare(ds, off, seed)
    original = load(ds, off, seed)
    original['actual'] = original.actual * 100 + 1
    original = original.iloc[[0, 600, 920, -1]].sample(frac=1, random_state=9)
    monkeypatch.setattr(h, 'load', lambda *args: original.copy())
    b = h.prepare(ds, off, seed)
    fields = h.COLUMNS + ['due', 'hard', 'job_id']
    x, y = [h.apply(frame, {'deadline_q':90}) for frame in [a, b]]
    pd.testing.assert_frame_equal(x.loc[y.index,fields], y[fields], check_exact=True)


def test_reject_hidden_columns_self_labels_undelayed_or_future_reports():
    ds, off = 'alibaba', 2160
    query = load(ds, off, 101).query('arrival>=0')[['job_id','arrival']].head(1)
    visible = _source(ds).loc[query.job_id,['grp','cpu','req']]
    hist = _history(ds, off).copy()
    with pytest.raises(ValueError, match='feature'):
        h._public_prior(ds,off,off,query.assign(actual=4.),visible,hist)
    with pytest.raises(ValueError, match='feature'):
        h._public_prior(ds,off,off,query,visible.assign(y=4.),hist)
    overlap = hist.rename(index={hist.index[0]:query.job_id.iat[0]})
    with pytest.raises(ValueError, match='order being forecast'):
        h._public_prior(ds,off,off,query,visible,overlap)
    for invalid in (off*3600, off*3600+1, hist.t.iloc[0]):
        hist.loc[hist.index[0],'reported'] = invalid
        with pytest.raises(ValueError, match='public'):
            h._public_prior(ds,off,off,query,visible,hist)


def test_group_specific_empirical_quantile_and_fallback():
    # 20 reports in the query's tier, 20 from a different tier at the same CPU/limit.
    prior = pd.DataFrame({'cpu':2, 't':0, 'req':86400, 'grp':['N']*20+['H']*20,
                          'y': np.arange(1,41)*1800, 'reported':158400},
                         index=[f'h{i}' for i in range(40)])
    x = pd.DataFrame({'job_id':['a','b'], 'arrival':[0.,1.]})
    visible = pd.DataFrame({'cpu':[2,2], 'grp':['N','rare'], 'req':86400}, index=['a','b'])
    p = h._public_prior('kestrel',48,48,x,visible,prior)
    assert p.hist_level.tolist() == ['qos_cpu_limit','limit']
    assert p.hist_count.tolist() == [20.,40.]
    assert p.hist_p90.tolist() == [9.,18.]
    assert p.hist_p95.tolist() == [9.5,19.]
    assert p.hist_last_h.tolist() == [44.,44.]


def diagnostics():
    # Hidden outcomes used only here for descriptive offline evaluation.
    print('dataset offset seed q n extended mean_extension_h historical_p90_hit_pct '
          'ideal_on_time_pct ideal_workload_pct ideal_hard_failure_pct')
    for ds, off, *_ in WINDOWS:
        for seed in CONF['seeds']:
            df = h.prepare(ds,off,seed)
            for q in (0,85,90,95):
                x = h.apply(df,{'deadline_q':q}).query('arrival>=0')
                ok = x.arrival + x.actual <= x.due
                hard = x.arrival + x.actual > x.hard
                hours = x.gpu_count*x.actual
                print(ds, off, seed, q, len(x), (x.due > x.prev_due).sum(),
                      (x.due - x.prev_due).mean(), (x.actual <= x.hist_p90).mean()*100,
                      ok.mean()*100, 100*hours[ok].sum()/hours.sum(), hard.mean()*100)


if __name__=='__main__':
    diagnostics()
