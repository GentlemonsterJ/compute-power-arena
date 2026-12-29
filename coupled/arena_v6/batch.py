"""Local, bounded queue repair. Proposals see only an immutable agent view.

The engine checks feasibility, never chooses an alternative schedule. Thus a
different policy can submit any physically feasible permutation of local work.
"""
from dataclasses import replace
from math import isfinite, fsum
from numbers import Real

from arena_v5.calendar_ops import Calendar, Span
from arena_v5.policies import best_choice, menu


def _booked_cost(v, w, c):
    """Value the exact incumbent, which need not lie on today's menu grid."""
    job, t = w.local_contract, w.booked
    start = 4 * t - v.quarter
    end = start + 4 * job.est
    # V5 repeats the published quarter-hour price forecast for long jobs.
    pr = v.prices
    k = int(start)
    bill = 0.
    while k < end:
        bill += (min(k + 1, end) - max(k, start)) * pr[k % len(pr)]
        k += 1
    if c['risk_mode'] in ('risk', 'timing'):
        fine = fsum(job.penalty(t + d) for d in job.samples) / len(job.samples)
    else:
        fine = max(0., t + job.est - job.due) * job.late_rate
    return bill * .25 * v.beta * job.gpu + fine


def propose_batch(v, c):
    """Greedy joint refit in deadline order. Keep every reservation on failure.

    Release selected reservations *together* on a private view, so even swaps
    with no intermediate free slot are feasible. No predicted gain is booked
    as realized cash. Standby has no incumbent time to value and remains FIFO
    within the engine's existing firm/deadline priority.
    """
    eligible = [w for w in v.work if not w.firm and w.booking == 'local'
                and w.start is None and w.booked is not None and w.booked > v.now
                and w.local_contract is not None and w.local_contract.arrival >= 0
                and w.booked <= v.now + c['forecast_h'] and w.booked + w.est <= w.hard]
    group = sorted(eligible, key=lambda w: (w.due, w.id))[:c.get('batch_limit', 6)]
    if not group:
        return ()
    selected = {w.id for w in group}
    slots = tuple(s for s in v.slots if s.jid not in selected)
    guard = v.firm_guard
    protect = guard is not None and any(w.booking == 'firm' and w.start is None for w in v.work)
    changes = []
    gain = 0.
    for w in group:
        scratch = replace(v, slots=slots, firm_guard=guard)
        best = best_choice(menu(scratch, w.local_contract, c))
        if best is None:
            return ()
        t, cost = best
        if t != w.booked:
            gain += _booked_cost(v, w, c) - cost
            changes.append((w.id, t))
        slots += (Span(w.id, t, min(t + w.reserve, w.hard), w.gpu, w.cpu),)
        if protect and t == v.now:
            guard += (Span(w.id, t, w.hard, w.gpu, w.cpu),)
    return tuple(changes) if gain > c.get('batch_min_gain', 1e-7) else ()


def apply_batch(engine, i, changes):
    """Commit once, or raise ValueError before any observable state changes."""
    if not changes:
        return 0
    if i not in range(len(engine.cal)) or len(changes) > engine.c.get('batch_limit', 6):
        raise ValueError('invalid batch size or site')
    moves = {}
    seen = set()
    for jid, t in changes:
        s = engine.pending[i].get(jid)
        if (jid in seen or s is None or s.ex != i or s.firm or s.booking != 'local'
                or s.start is not None or s.status != 'waiting' or s.settled is not None):
            raise ValueError('duplicate or unavailable local job')
        if (isinstance(t, bool) or not isinstance(t, Real) or not isfinite(t)
                or t < max(engine.now, s.earliest) or t >= s.j.hard or t + s.j.est > s.j.hard):
            raise ValueError('invalid proposed start')
        seen.add(jid)
        if s.booked != t:
            moves[jid] = (s, float(t), min(t + s.j.reserve, s.j.hard))
    if not moves:
        return 0

    old = engine.cal[i]
    spans = [x for x in old.snapshot() if x.jid not in moves]
    spans.extend(Span(jid, t, end, s.j.gpu, s.j.cpu) for jid, (s, t, end) in moves.items())
    final = Calendar(old.gpus, old.cpus, spans)
    immediate = [s for s, t, _ in moves.values() if t == engine.now]
    if immediate and engine.protect and any(w.booking == 'firm' for w in engine.pending[i].values()):
        # A simultaneous set of new starts must also fit if every one overruns.
        worst = list(engine.protection(i))
        worst.extend(Span(s.j.id, engine.now, s.j.hard, s.j.gpu, s.j.cpu) for s in immediate)
        Calendar(old.gpus, old.cpus, worst)

    engine.cal[i] = final
    for jid, (s, t, end) in moves.items():
        previous = s.booked
        s.target = s.booked = t
        s.hold = end
        s.shifts += 1
        if t > engine.now:
            # V5 checks status and current booked time when consuming 'open'.
            engine.push(t, 'open', jid)
        engine.movement(s, 'batch_revision', previous)
    for s in immediate:
        engine.start(s)
    engine.standby(i)
    return len(moves)
