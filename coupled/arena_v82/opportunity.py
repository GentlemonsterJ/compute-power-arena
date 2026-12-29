"""Incremental local GPU shortage cost for a public contract, in AUD.

Pure, site-local price estimate. It replaces the old surcharge; it is not a
new cash flow. Arrival and service estimates use no realized job durations.
"""
import numpy as np
from scipy.special import gammainc


def _stats(view, config):
    """Shrink the site's active local contract averages toward one prior card."""
    mass = float(config.get('prior_cards', 1.0))
    duration = float(config.get('prior_duration_h', 1.0))
    rate = float(config.get('prior_aud_per_gpu_h', 0.02))
    if not (mass > 0 and duration > 0 and rate >= 0 and np.isfinite(mass+duration+rate)):
        raise ValueError('invalid opportunity prior')
    value, hours = mass*rate, mass*duration
    queue = []
    for w in view.work:
        if w.firm or w.local_contract is None:
            continue
        mass += w.gpu
        hours += w.est*w.gpu
        value += w.local_contract.late_rate
        # Unbooked standby cannot also contribute to reserved capacity.
        if w.start is None and w.booked is None:
            begin = max(view.now, w.ready)
            end = min(w.hard, begin + w.est)
            if end > begin:
                queue.append((begin, end, w.gpu))
    return value/mass, hours/mass, queue


def _tail_integral(n, age, intensity, duration):
    """Integral from 0 to age of P[Poisson(intensity * min(1,t/duration)) >= n]."""
    if intensity == 0:
        return np.where(n <= 0, age, 0.)
    k = np.maximum(n, 1)
    ramp = np.minimum(age, duration)
    mu = intensity*(ramp/duration)
    # Integral in mu of the Poisson tail Q(k, mu) is mu Q(k, mu) - k Q(k+1, mu).
    val = age*gammainc(k, mu) - (duration/intensity)*k*gammainc(k+1, mu)
    return np.where(n <= 0, age, val)


def opportunity(view, req, starts, existing, config=None):
    """Return replacement opportunity costs, one per feasible candidate start.

    Existing is checked for alignment only. None of its values enter the new
    estimate. Electricity, SLA risk for the *new* order, and billing are separate.
    """
    starts = np.asarray(starts, dtype=float)
    if starts.ndim != 1 or starts.shape != np.shape(existing):
        raise ValueError('expected aligned one-dimensional cost and start arrays')
    if not starts.size:
        return starts.copy()
    if (not np.isfinite(starts).all() or np.any(starts < view.now-1e-9)
            or not 0 < req.gpu <= view.capacity or not req.est > 0
            or not np.isfinite(view.recent_demand) or view.recent_demand < 0):
        raise ValueError('invalid local capacity, time or history')
    stops = np.minimum(starts+req.est, req.hard)
    if np.any(stops <= starts):
        raise ValueError('no service interval before termination')
    rate, duration, queue = _stats(view, config or {})
    intensity = view.recent_demand/24.
    if not queue and not intensity:
        return np.zeros_like(starts)
    # Reservation and standby change headroom at exact event times. Integrate
    # once on their union with all candidate boundaries, without hour rounding.
    end = stops.max()
    spans = [(s.start,s.end,s.gpu) for s in view.slots if s.end>view.now and s.start<end]
    spans.extend(queue)
    edges = [np.array([view.now]), starts, stops]
    if spans:
        a,b,g = np.asarray(spans, dtype=float).T
        edges.extend([np.clip(a,view.now,end), np.clip(b,view.now,end)])
    t = np.unique(np.concatenate(edges))
    events = np.zeros(len(t))
    if spans:
        np.add.at(events, np.searchsorted(t,edges[-2]), g)
        np.add.at(events, np.searchsorted(t,edges[-1]), -g)
    free = view.capacity-events.cumsum()[:-1]
    age = np.maximum(0., t-view.now)
    occupied = np.zeros_like(free)
    for j in range(int(req.gpu)):
        n = free-j
        occupied += (_tail_integral(n,age[1:],intensity,duration)
                     - _tail_integral(n,age[:-1],intensity,duration))
    area = np.r_[0., np.cumsum(np.clip(occupied,0.,req.gpu*np.diff(t)))]
    return rate*(area[np.searchsorted(t,stops)]-area[np.searchsorted(t,starts)])
