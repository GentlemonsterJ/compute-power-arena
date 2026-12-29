"""Public duration prior and frozen-budget deadlines for the D workload.

Only the environment calls prepare(). The policy-facing distribution is
constructed without a query duration, a future row or any simulator handle.
"""
from functools import lru_cache
import json

import numpy as np
import pandas as pd

from arena_v4.inputs import CONF, PRED, SVC, _history, _source, load


QUANTILES = (50, 75, 85, 90, 95)
PROBES = 21
PROBS = np.r_[np.array(QUANTILES) / 100, (np.arange(PROBES) + .5) / PROBES]
COLUMNS = [f'hist_p{k}' for k in QUANTILES] + [
    'hist_count', 'hist_last_h', 'hist_level', 'samples_json']


def _public_prior(dataset, offset, cutoff, query, features, reports):
    """Use only previously reported durations and submission-time query features."""
    if set(query) != {'job_id', 'arrival'} or set(features) != {'cpu', 'grp', 'req'}:
        raise ValueError('Unexpected feature at the V5 history boundary')
    if dataset not in ('kestrel', 'alibaba'):
        raise ValueError('Unknown trace')
    if query.empty:
        return pd.DataFrame(index=query.index, columns=COLUMNS)
    if not query.job_id.is_unique or not reports.index.is_unique:
        raise ValueError('Duplicate query or history ID')
    if not reports.index.intersection(query.job_id).empty:
        raise ValueError('History contains an order being forecast')
    if not (offset + query.arrival.min() >= cutoff and
            (reports.reported < cutoff * 3600).all() and
            (reports.t + reports.y + PRED['report_delay_s'] <= reports.reported).all()):
        raise ValueError('Reports must be public before their phase begins')
    if len(reports) < PRED['min_global'] or not reports.y.between(300, 86400).all():
        raise ValueError('Insufficient or out-of-scope history')

    # Match the existing contract strata. Older reports keep their actual
    # submission hours. New orders use only their simulated arrival clock.
    attrs = features.loc[query.job_id]
    groups = reports.grp.to_numpy()
    buckets = np.searchsorted(PRED['cpu_bins'], reports.cpu)
    limits = reports.req.to_numpy()
    blocks = (reports.t.to_numpy() % 86400) // 21600
    durations = reports.y.to_numpy() / 3600.
    published = reports.reported.to_numpy() / 3600.
    minimum = PRED['min_cond']

    @lru_cache(None)
    def lookup(group, cpu_bucket, limit, block):
        g = (groups == group)
        b = (buckets == cpu_bucket)
        if dataset == 'kestrel':
            r = (limits == limit)
            groups_to_try = [('qos_cpu_limit', g & b & r),
                             ('qos_limit', g & r), ('limit', r)]
        else:
            groups_to_try = [('org_cpu_block', g & b & (blocks == block)),
                             ('org_cpu', g & b), ('org', g), ('cpu', b)]
        level, mask = next(((k, m) for k, m in groups_to_try if m.sum() >= minimum),
                           ('global', np.ones(len(groups), dtype=bool)))
        # Inverse empirical CDF, including repeated observations. Fallback
        # Kestrel durations are censored at the requested limit, like V4.
        values = np.sort(durations[mask])
        if dataset == 'kestrel':
            if not np.isfinite(limit) or limit <= 0:
                raise ValueError('Missing Kestrel request limit')
            values = np.minimum(values, limit / 3600.)
        at = np.ceil(PROBS * len(values)).astype(int) - 1
        stats = values[at].tolist()
        return (*stats[:len(QUANTILES)], float(len(values)), float(published[mask].max()),
                level, json.dumps(stats[len(QUANTILES):], allow_nan=False, separators=(',', ':')))

    seconds = np.rint((query.arrival.to_numpy() + offset) * 3600).astype(int)
    out = [lookup(row.grp, np.searchsorted(PRED['cpu_bins'], row.cpu),
                  row.req, int(sec % 86400 // 21600))
           for row, sec in zip(attrs.itertuples(), seconds)]
    return pd.DataFrame(out, columns=COLUMNS, index=query.index)


def prepare(dataset, offset, seed):
    """Add one pre-window prior per order to V4's frozen cohort."""
    frame = load(dataset, offset, seed)
    visible = _source(dataset).loc[frame.job_id, ['cpu', 'grp', 'req']]
    parts = []
    for phase, cutoff in ((frame.arrival < 0, offset - CONF['warm']),
                          (frame.arrival >= 0, offset)):
        h = _history(dataset, cutoff)
        if not h.index.intersection(frame.job_id).empty:
            raise ValueError('Historical reports overlap the replay cohort')
        q = frame.loc[phase, ['job_id', 'arrival']]
        parts.append(_public_prior(dataset, offset, cutoff, q, visible, h))
    priors = pd.concat(parts).reindex(frame.index)
    if priors.isna().any().any():
        raise ValueError('Missing duration distribution')
    augmented = frame.join(priors, validate='one_to_one')
    augmented.attrs.update(frame.attrs)
    augmented.attrs.update(history_clock='strict_phase_start', duration_sample_count=PROBES)
    augmented['prev_due'] = frame.due
    augmented['prev_hard'] = frame.hard
    return augmented


def apply(df, c):
    """Extend only customer deadlines. Do not alter reserve, income or penalty scale."""
    out = df.copy()
    if 'prev_due' not in out:
        out['prev_due'], out['prev_hard'] = out.due, out.hard
    out['due'] = out.prev_due
    out['hard'] = out.prev_hard
    level = c.get('deadline_q')
    if level in (None, 0):
        return out
    if level not in (85, 90, 95):
        raise ValueError('Expected deadline_q = 0, 85, 90 or 95')
    x = out.loc[out.arrival >= 0]
    wait = x.tier.map(dict(zip(SVC['names'], SVC['wait'])))
    prior = x[f'hist_p{int(level)}']
    if wait.isna().any() or not (np.isfinite(prior) & (prior > 0)).all():
        raise ValueError('Invalid tier or prior for deadline calibration')
    due = np.maximum(x.prev_due, x.arrival + prior + wait)
    out.loc[x.index, 'due'] = due
    out.loc[x.index, 'hard'] = x.prev_hard + (due - x.prev_due)
    if not (out.hard < CONF['hours'] + CONF['tail']).all():
        raise ValueError('New deadlines require a longer tail')
    return out
