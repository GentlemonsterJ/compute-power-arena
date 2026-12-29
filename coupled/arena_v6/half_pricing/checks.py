"""Post-run reference checks. No pricing or scheduling decision calls this module."""
import numpy as np
import pandas as pd

from arena_v5.verify import _check, _require, EPS
from arena_v6.half_market.checks import verify_path as verify_hybrid


def verify_path(y, hw, cpu, hours, off, c, x):
    """Reconstruct signed public terms from the frozen contract and the winning bid."""
    scaled = c['scaled_sla']
    _require(isinstance(scaled, (bool, np.bool_)), 'explicit public SLA mode')
    j = y['jobs'].set_index('job_id', verify_integrity=True)
    ids = pd.Index(x.job_id.astype(str))
    _require(len(j) == len(x) and ids.is_unique and ids.isin(j.index).all(), 'original job IDs')
    j = j.loc[ids]
    published = j.public.to_numpy(bool)
    signed = published & (j.owner.to_numpy() >= 0)
    budget = x.customer.to_numpy(float)[signed]
    _require(np.isfinite(budget) & (budget > 0), 'positive public reserve')
    gross = (j.unit_price.to_numpy(float)[signed] * x.contract.to_numpy(float)[signed]
             * x.gpu_count.to_numpy(float)[signed])
    _check(j.customer.to_numpy()[signed], gross, 'signed invoice', EPS)
    factor = gross / budget if scaled else np.ones_like(gross)

    # The legacy auditor expects source terms to match the signed table exactly.
    # Only project the two independently validated columns for awarded public jobs.
    source = x.copy() if scaled else x
    rate_errors = []
    terms = {}
    for field in ('delay_penalty_rate', 'termination_penalty'):
        expected = x[field].to_numpy(float)[signed] * factor
        actual = j[field].to_numpy(float)[signed]
        rate_errors.append(_check(actual, expected, 'signed public '+field, EPS))
        terms[field] = expected
        if scaled and signed.any():
            source.loc[signed, field] = actual

    late_hours = np.maximum(0., j.settled.to_numpy(float)[signed] - x.due.to_numpy(float)[signed])
    failed = j.status.to_numpy()[signed] == 'terminated'
    expected_fine = np.where(failed, terms['termination_penalty'], late_hours * terms['delay_penalty_rate'])
    fine_error = _check(j.fine.to_numpy()[signed], expected_fine, 'public SLA settlement', EPS)
    result = verify_hybrid(y, hw, cpu, hours, off, c, source)
    _require(result['verified_public_wins'] == int(signed.sum()), 'signed public cohort')
    result.update(scaled_sla=bool(scaled), verified_scaled_awards=int(signed.sum()) if scaled else 0,
                  max_sla_term_error=max(rate_errors), max_public_fine_error=fine_error)
    return result
