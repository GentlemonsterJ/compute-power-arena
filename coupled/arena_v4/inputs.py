"""Read-only V4 workload adapter. Only the environment receives the full DataFrame.

The default preserves archived D contracts. 'causal' replays the same D cohort
with a matched, published-only history and independently keyed synthetic fields.
"""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
COUPLED = HERE.parent
B = COUPLED / 'benchmark_v2'
DATA = COUPLED / 'arena_data_v3/data'
MODEL = json.loads((B / 'configs/model.json').read_text())
SITES = json.loads((B / 'configs/sites.json').read_text())
SVC = json.loads((B / 'configs/services.json').read_text())
CONF = json.loads((B / 'config.json').read_text())
PRED = json.loads((COUPLED / 'arena_stages/V2/pred_config.json').read_text())
SELECT = json.loads((COUPLED / 'arena_v2/calibration/selection.json').read_text())
SOURCES = json.loads((DATA / 'sources.json').read_text())
GPU = {'kestrel': 'H100', 'alibaba': 'A100-SXM4-80GB'}
WINDOWS = pd.read_csv(B / 'inputs/windows.csv').set_index(['dataset', 'offset'])
COHORTS = pd.read_csv(B / 'inputs/cohorts.csv').set_index(['dataset', 'offset', 'seed', 'cohort'])
DIGESTS = {path: digest for digest, path in
           (line.split('  ', 1) for line in (B/'inputs/provenance.sha256').read_text().splitlines())}
VARIANTS = ('frozen', 'clock_history', 'id_only', 'causal')


def _check(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Frozen input checksum mismatch: {path}')


def _window(dataset, offset):
    if (dataset, offset) not in WINDOWS.index:
        raise ValueError(f'Unknown D window {(dataset, offset)}')
    return WINDOWS.loc[dataset, offset]


def hardware(dataset, offset):
    """Apply the archived site weights and power formula at the historical GPU count."""
    n = int(_window(dataset, offset).gpu_total)
    weights = np.asarray(SITES['weights']) * n
    cap = weights.astype(int)
    cap[np.argsort(cap - weights, kind='stable')[:n-cap.sum()]] += 1
    pue = np.asarray(SITES['pue'])
    spec = MODEL[dataset]
    idle = pue * cap * (spec['idle_gpu_kW'] + np.asarray(SITES['fixed_w']) / 1000) / 1000
    beta = pue * (np.asarray(SITES['active']) * spec['tdp_kW'] - spec['idle_gpu_kW']) / 1000
    if cap.min() < 1 or cap.sum() != n or min(*idle, *beta) < 0:
        raise ValueError('Invalid hardware config')
    return idle, beta, cap


def cpu_capacity(cap):
    """Illustrative processor-request slots per site, not physical core measurements."""
    return np.maximum(MODEL['cpu_node_floor'], MODEL['cpu_per_gpu'] * np.asarray(cap, dtype=int))


@lru_cache(maxsize=2)
def _source(dataset):
    file = DATA / f'{dataset}_source.parquet'
    _check(file, DIGESTS[str(file.relative_to(COUPLED))])
    s = pd.read_parquet(file).set_index('job_id', verify_integrity=True)
    if len(s) != SOURCES[dataset]['selected'] or not s.index.equals(s.index.astype(int).astype(str)):
        raise ValueError('Missing or ambiguous trace IDs')
    if not (np.isfinite(s.cpu) & (s.cpu > 0) & (s.cpu % 1 == 0)).all():
        raise ValueError('Invalid aggregate CPU requests')
    return s


@lru_cache(maxsize=1)
def _kestrel_end():
    # Historical eligibility gate only. No start, wait or completion feature enters a query.
    meta = SOURCES['kestrel']
    file = COUPLED.parent / 'data/raw' / meta['raw_filename']
    _check(file, meta['raw_sha256'])
    x = pd.read_csv(file, usecols=['sample_no', 'end_utc'], dtype={'sample_no': str})
    end = pd.to_datetime(x.end_utc, utc=True)
    return pd.Series((end - pd.Timestamp('2025-01-01', tz='UTC')).dt.total_seconds().to_numpy(),
                     index=x.sample_no)


@lru_cache(maxsize=8)
def _history(dataset, cutoff):
    """Strict history as of a cohort boundary, restricted to past D-like reports."""
    source = _source(dataset)
    prior = source[source.t < cutoff * 3600].copy()
    if dataset == 'kestrel':
        prior['reported'] = _kestrel_end().loc[prior.index] + PRED['report_delay_s']
        if not (prior.reported >= prior.t + prior.y + PRED['report_delay_s']).all():
            raise ValueError('Kestrel report clock mismatch')
    else:
        prior['reported'] = prior.t + prior.y + PRED['report_delay_s']
    available = prior.loc[prior.reported < cutoff * 3600]
    # Only published labels can participate in this offline calibration.
    h = available[available.y.between(300, 86400)]
    h = h.sort_values(['reported', 'y'], kind='stable').tail(PRED['history_size'])
    if len(h) < max(PRED['knn_size'], PRED['min_global']) or SELECT[dataset]['freeze'] > cutoff:
        raise ValueError('Insufficient prior history for this replay')
    return h


def _keyed(dataset, seed, ids, field):
    """Uniform [0, 1) from 53 bits. Independent of row order, count or unrelated draws."""
    prefix = f'arena_v4/{dataset}/{seed}/{field}/'.encode()
    def draw(jid):
        return (int.from_bytes(sha256(prefix + str(jid).encode()).digest()[:8], 'big') >> 11) / 2**53
    return np.fromiter((draw(j) for j in ids), dtype=float, count=len(ids))


def _assign(dataset, seed, ids):
    thresholds = np.cumsum(CONF['owners'])
    owner = np.searchsorted(thresholds, _keyed(dataset, seed, ids, 'owner'), side='right')
    mobile = _keyed(dataset, seed, ids, 'migration') < CONF['mobility']
    low, high = MODEL['data_GB']
    volume = low + (high - low) * _keyed(dataset, seed, ids, 'volume')
    # Existing tier uses a per-ID stream already, preserved across all arms.
    return owner, mobile, .9 * volume, .1 * volume


def _predict(dataset, offset, query, source_features, history):
    """Visible query fields only. Estimator families fixed before these test weeks."""
    if set(query) != {'job_id', 'arrival'} or set(source_features) != {'cpu', 'grp', 'req'}:
        raise ValueError('Unexpected feature at forecast boundary')
    if not history.index.intersection(query.job_id).empty:
        raise ValueError('Same record in reports and query')
    if not history.reported.max() < 3600 * (offset + query.arrival.min()):
        raise ValueError('Future publication in prediction history')
    attrs = source_features.loc[query.job_id]
    hg = history.grp.to_numpy()
    hb = np.searchsorted(PRED['cpu_bins'], history.cpu)
    hr = history.req.to_numpy()
    hh = (history.t.to_numpy() % 86400) / 3600
    hc = np.log2(1 + history.cpu.to_numpy())
    hy = history.y.to_numpy()
    w = PRED['distance_weights']

    def qpair(values):
        idx = ((len(values) - 1) * np.array([.50, .85])).astype(int)
        return np.partition(values, idx)[idx] / 3600

    glob = qpair(hy)
    @lru_cache(maxsize=None)
    def group_pair(group, bucket, limit, sixhour):
        g = hg == group
        c = hb == bucket
        if dataset == 'kestrel':
            r = hr == limit
            masks = (g & c & r, g & r, r)
        else:
            masks = (g & c & (hh // 6 == sixhour), g & c, g, c)
        for mask in masks:
            if mask.sum() >= PRED['min_cond']:
                return np.minimum(qpair(hy[mask]), limit / 3600)
        return np.minimum(glob, limit / 3600)

    values = []
    # Round to the original resolution before assigning six-hour buckets.
    seconds = np.rint((offset + query.arrival.to_numpy()) * 3600).astype(int)
    for row, sec in zip(attrs.itertuples(), seconds):
        hour = (sec % 86400) / 3600
        med, high = group_pair(row.grp, np.searchsorted(PRED['cpu_bins'], row.cpu),
                               row.req, int(hour // 6))
        if dataset == 'kestrel':
            est, low, upper = med, med, high
        else:
            delta = np.abs(hh - hour)
            dist = (w['cpu_log2'] * abs(hc - np.log2(1 + row.cpu))
                    + w['group_mismatch'] * (hg != row.grp)
                    + w['cyclic_hour'] * np.minimum(delta, 24 - delta) / 12)
            ix = np.argsort(dist[::-1], kind='stable')[:PRED['knn_size']]
            est = qpair(hy[::-1][ix])[0]
            low, upper = glob
        reserve = max(est, low + (upper - low) * 25/35)
        quantum = SVC['billing_quantum_h']
        contract = np.ceil((med + high) / 2 / quantum) * quantum
        values.append((est, reserve, contract))
    return np.array(values)


def _rebuild(dataset, offset, df):
    features = _source(dataset)[['cpu', 'grp', 'req']]
    for phase, cutoff in [(df.arrival < 0, offset - CONF['warm']), (df.arrival >= 0, offset)]:
        q = df.loc[phase, ['job_id', 'arrival']]
        h = _history(dataset, cutoff)
        df.loc[phase, ['est', 'reserve', 'contract']] = _predict(dataset, offset, q, features, h)
    tiers = pd.Index(SVC['names']).get_indexer(df.tier)
    if (tiers < 0).any():
        raise ValueError('Unknown service class')
    def rates(k):
        return np.asarray(SVC[k])[tiers]
    df['customer'] = df.contract * SVC['base_aud_per_h'] * rates('price')
    df['due'] = df.arrival + df.contract + rates('wait')
    df['hard'] = df.due + rates('grace')
    df['delay_penalty_rate'] = df.customer * rates('late') / rates('grace')
    df['termination_penalty'] = df.customer * rates('termination')


def load(dataset, offset, seed, variant='frozen'):
    """Return the entire environment trace, sorted by relative hours and source ID."""
    meta = _window(dataset, offset)
    if seed not in CONF['seeds'] or variant not in VARIANTS:
        raise ValueError(f'Unsupported seed or data variant: {seed}, {variant}')
    path = B / 'inputs' / f'{dataset}_{offset}_{seed}.parquet'
    digest = COHORTS.loc[(dataset, offset, seed, 'test'), 'sha256']
    _check(path, digest)
    df = pd.read_parquet(path)
    s = _source(dataset).loc[df.job_id]
    if not df.job_id.is_unique or not df.job_id.equals(df.job_id.astype(str)):
        raise ValueError('Invalid IDs')
    if len(df) != meta.jobs + meta.warm_n or (df.arrival < 0).sum() != meta.warm_n:
        raise ValueError('Incomplete input cohort')
    if not np.allclose(df.actual * 3600, s.y, rtol=0, atol=1e-7):
        raise ValueError('Hidden reference mismatch')
    df['cpu'] = s.cpu.to_numpy(dtype=int)
    df['gpu_count'] = 1
    df['gpu_type'] = GPU[dataset]
    if variant in ('id_only', 'causal'):
        df['owner'], df['transferable'], df['input_data_size'], df['output_data_size'] = _assign(
            dataset, seed, df.job_id)
    if variant in ('clock_history', 'causal'):
        _rebuild(dataset, offset, df)
    if not (df.arrival.between(-CONF['warm'], CONF['hours'], inclusive='left').all()
            and (df.est > 0).all() and (df.reserve >= df.est).all()
            and (df.arrival < df.due).all() and (df.due < df.hard).all()
            and (df.hard < CONF['hours'] + CONF['tail']).all()
            and (df.termination_penalty + 1e-9 >= df.delay_penalty_rate * (df.hard - df.due)).all()
            and df.owner.between(0, 3).all() and not df.isna().any().any()):
        raise ValueError('Invalid order, price or deadline')
    df.attrs.update(variant=variant, dataset=dataset, offset=int(offset), seed=int(seed),
                    archive_sha256=digest, real_cpu_field='processors_req' if dataset == 'kestrel' else 'cpu_request',
                    time_source='D_uniform_offline', tier_source='synthetic_keyed', truth_column='actual',
                    prior_source='D_reported_history' if variant in ('clock_history', 'causal') else 'D_frozen',
                    exogenous_source='per_ID' if variant in ('id_only', 'causal') else 'D_frozen')
    return df
