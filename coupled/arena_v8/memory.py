"""V8 per-site memory. Only invitations, public notices and own receipts enter here.

Times are simulated hours. Prices are AUD per contract GPU-hour. Amounts are AUD.
A registered competitor is not necessarily a valid bidder. A winning price
is a selection-biased observation and never a label for the losing offers.
"""
from bisect import bisect_left
from math import isclose, isfinite


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def _ratio(n, d):
    return n / d if d else None


def _price_stats(events):
    observed = [m for m in events if m['price'] is not None]
    values = [m['price'] for m in observed]
    # Least-squares drift per public auction, respecting simultaneous arrivals.
    slope = None
    if len(observed) >= 2:
        mid = sum(e['seq'] for e in observed) / len(observed)
        slope = sum((e['seq'] - mid) * e['price'] for e in observed) / sum(
            (e['seq'] - mid)**2 for e in observed)
    return dict(n=len(values), missing=not values, mean=_mean(values),
                last=values[-1] if values else None, drift_per_round=slope)


def _window(events, dc, now):
    n = len(events)
    wins = [e for e in events if e['winner'] is not None]
    rivals = {}
    for i in range(4):
        if i == dc:
            continue
        entered = [e for e in events if i in e['registered']]
        won = [e for e in wins if e['winner'] == i]
        rivals[str(i)] = dict(
            registered=len(entered), wins=len(won), participation=_ratio(len(entered), n),
            win_share=_ratio(len(won), n), wins_if_registered=_ratio(len(won), len(entered)),
            since_entry_h=now-entered[-1]['now'] if entered else None,
            since_win_h=now-won[-1]['now'] if won else None,
            prices=_price_stats(won),
            single_prices=_price_stats([e for e in won if len(e['registered']) == 1]),
            multi_prices=_price_stats([e for e in won if len(e['registered']) >= 2]))
    return dict(n=n, span_h=now-events[0]['now'] if n else None,
                no_registration=sum(not e['registered'] for e in events),
                registered_no_sale=sum(bool(e['registered']) and e['winner'] is None for e in events),
                single_sales=sum(len(e['registered']) == 1 for e in wins),
                multi_sales=sum(len(e['registered']) >= 2 for e in wins),
                rivals=rivals)


def _finite(*values):
    if not all(isfinite(v) for v in values):
        raise ValueError("nonfinite observation")


class Memory:
    """One memory per DC. Snapshot copies contain only scalars and immutable tuples."""

    def __init__(self, dc, cfg=None):
        self.dc = int(dc)
        if self.dc not in range(4):
            raise ValueError("invalid site")
        cfg = cfg or {}
        self.rounds = tuple(cfg.get("round_windows", (8, 32, 128)))
        self.hours = tuple(cfg.get("hour_windows", (6, 24, 72)))
        self.similar = int(cfg.get("similar_limit", 20))
        self.short = int(cfg.get("short_limit", 8))
        if min(self.similar, self.short, *self.rounds, *self.hours) <= 0:
            raise ValueError("history windows must be positive")
        self.events = []
        self.awards = []
        self.pending = {}
        self.settled = []
        self._clock = float('-inf')
        self._times = []
        self._by_job = {}
        self._receipts = {}

    def _check_time(self, now):
        _finite(now)
        if now < self._clock:
            raise ValueError("past view requested after later feedback")

    def announce(self, req, notice):
        """Record one post-clear announcement, including for a nonparticipant."""
        now = float(notice.now)
        self._check_time(now)
        if req.id != notice.id or req.owner != -1 or notice.owner != -1:
            raise ValueError("mismatched public invitation")
        if req.id in self._by_job:
            raise ValueError("duplicate announcement")
        registered = tuple(map(int, notice.registered))
        if len(set(registered)) != len(registered) or not set(registered) <= {0, 1, 2, 3}:
            raise ValueError("invalid public roster")
        winner = None if notice.winner is None else int(notice.winner)
        if winner is not None and winner not in registered:
            raise ValueError("winner outside roster")
        if winner is None and (notice.price is not None or notice.start is not None):
            raise ValueError("unsold order cannot have a contract")
        if req.id in self._receipts and self._receipts[req.id]['won'] != (winner == self.dc):
            raise ValueError("own receipt conflicts with notice")
        # Whitelist shared fields. No customer budget, private queue, losing
        # quotes, true duration, outcome or execution record can enter this event.
        row = dict(seq=len(self.events)+1, job_id=req.id, now=now,
                   registered=registered, winner=winner,
                   price=None if notice.price is None else float(notice.price),
                   start=None if notice.start is None else float(notice.start),
                   model=req.model, gpu=int(req.gpu), est=float(req.est),
                   hours=float(req.hours), due=float(req.due), hard=float(req.hard),
                   termination=float(req.rules.termination),
                   late_per_hour=float(req.rules.late_per_hour))
        self.events.append(row)
        self._by_job[req.id] = row
        self._times.append(now)
        if winner is not None:
            self.awards.append(row.copy())
        self._clock = now

    def record(self, job_id, time, unit, start, cost, expected_margin, hours):
        """Save the site's sealed offer separately until its own receipt arrives."""
        self._check_time(time)
        _finite(unit, start, cost, expected_margin, hours)
        if job_id in self.pending or job_id in self._receipts or job_id in self._by_job:
            raise ValueError("duplicate or post-clear quote")
        self.pending[job_id] = dict(job_id=job_id, submitted=float(time),
                                    unit=float(unit), start=float(start), hours=float(hours),
                                    cost=float(cost), expected_margin=float(expected_margin))
        self._clock = float(time)

    def receive(self, job_id, settled, now, won, payment, credit, energy):
        """Join by job, in receipt order. Losses arrive immediately, bills can lag."""
        self._check_time(now)
        _finite(settled, payment, credit, energy)
        bid = self.pending.get(job_id)
        if bid is None:
            raise ValueError("duplicate receipt or unknown quote")
        if not bid['submitted'] <= settled <= now:
            raise ValueError("receipt precedes settlement or submission")
        if not won and (payment or credit or energy):
            raise ValueError("lost public offer cannot have settlement flows")
        event = self._by_job.get(job_id)
        if event is not None and bool(won) != (event['winner'] == self.dc):
            raise ValueError("own receipt conflicts with notice")
        row = dict(bid, settled=float(settled), time=float(now), won=bool(won),
                   payment=float(payment), credit=float(credit), energy=float(energy),
                   reward=float(payment-credit-energy))
        self.settled.append(row)
        self._receipts[job_id] = row
        del self.pending[job_id]
        self._clock = float(now)

    def history(self, now):
        """Full detached history at the live decision time, never a retrospective query."""
        self._check_time(now)
        return dict(dc=self.dc, now=float(now),
                    events=[e.copy() for e in self.events],
                    pending=[b.copy() for b in self.pending.values()],
                    settled=[s.copy() for s in self.settled])

    def snapshot(self, now, req, roster=None):
        """Before registration roster=None. During sealed bidding only names are added."""
        now = float(now)
        self._check_time(now)
        if req.id in self._by_job or req.id in self.pending or req.id in self._receipts:
            raise ValueError("current decision already recorded")
        windows = {f'last_{k}': _window(self.events[-k:], self.dc, now) for k in self.rounds}
        for h in self.hours:
            idx = bisect_left(self._times, now-h)
            windows[f'hours_{h}'] = _window(self.events[idx:], self.dc, now)
        # Match a public SLA class and a factor-of-two band in contracted hours.
        similar = []
        for e in reversed(self.events):
            if (e['model'] == req.model and e['gpu'] == req.gpu and
                    isclose(e['termination'], req.rules.termination) and
                    isclose(e['late_per_hour'], req.rules.late_per_hour) and
                    .5*req.hours <= e['hours'] <= 2*req.hours):
                similar.append(e)
                if len(similar) == self.similar:
                    break
        windows[f'similar_{self.similar}'] = _window(similar[::-1], self.dc, now)
        delivered = [r for r in self.settled if r['won']]
        own = dict(pending_count=len(self.pending),
                   pending_hours=sum(r['hours'] for r in self.pending.values()),
                   receipts=len(self.settled), won_receipts=len(delivered),
                   contribution=sum(r['reward'] for r in self.settled),
                   mean_error_if_won=_mean([r['reward']-r['expected_margin'] for r in delivered]),
                   recent_receipts=[s.copy() for s in self.settled[-self.short:]],
                   recent_pending=[b.copy() for b in list(self.pending.values())[-self.short:]])
        return dict(dc=self.dc, now=now, roster=None if roster is None else tuple(map(int, roster)),
                    last_seq=len(self.events), windows=windows, own=own,
                    recent=[e.copy() for e in self.events[-self.short:]])
