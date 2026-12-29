"""Optional V6 seller diagnostic. Only the pre-roster choice of slot changes."""
from math import isfinite

from arena_v5.calendar_ops import Calendar
from arena_v5.market import Market
from arena_v5.policies import menu
from .rights import Account, Replay, RightsMarket, Screen


def _cost_limit(v, r, c):
    """The V5 Rule.register ceiling in AUD, including its strict comparison."""
    old = [p for p in v.notices if p.owner != v.dc]
    rivals = sum(len(set(p.registered) - {v.dc}) for p in old) / (len(old) or 1)
    prints = [p.price for p in old if p.price is not None]
    b = c['prior_trials']
    ref = (b * c['prior_price'] + sum(prints)) / (b + len(prints))
    willingness = min(c['max_offer_price'], ref * (1 + 1 / (1 + rivals)))
    hazard = 0 if c['risk_mode'] == 'risk' else c['delivery_hazard']
    return willingness * r.hours * (1 - hazard)


def alternative(v, r, c, plan, sold, quota_active):
    """Seller-side search. No live ledger, full calendar, or other sellers' bids."""
    local = Calendar(v.capacity, v.cpu_capacity, v.slots)
    shadow = Account(v.capacity, c['block_h'], quota_active)
    shadow.plan = plan  # immutable published tuple of frozen Limit objects
    shadow.sold = dict(sold)
    mode = c['booking_mode']
    kinds = ('firm', 'soft') if mode == 'choice' else (mode,)
    opts = ((t, price, kind) for kind in kinds
            for t, price in menu(v, r, c, remote=True, booking=kind)
            if isfinite(price) and not any(shadow.evaluate(local, r, t)[:2]))
    return min(opts, key=lambda x: (round(x[1], 10), x[2] != 'firm', x[0]), default=None)


class ReslotScreen(Screen):
    """Keep the parent screen as an exact first-choice audit and independent gate."""
    def __init__(self, agent, account, cal, audit, alternatives):
        super().__init__(agent, account, cal, audit)
        self.alternatives = alternatives

    def register(self, v, r):
        count = len(self.audit)
        if super().register(v, r):
            return True
        if len(self.audit) == count:
            # No V5 candidate cleared the original registration threshold.
            return False
        now, dc, jid, first, keep, quota = self.audit[-1]
        opt = alternative(v, r, self.agent.c, self.book.plan,
                          self.book.sold.copy(), self.book.quota_active)
        eligible = opt is not None and opt[1] < _cost_limit(v, r, self.agent.c)
        self.alternatives.append(dict(time=now, dc=dc, job_id=jid, first_start=first,
                                      reserve_block=keep, quota_block=quota,
                                      alt_start=opt[0] if opt else None,
                                      alt_cost=opt[1] if opt else None, eligible=eligible))
        if not eligible:
            return False
        if any(self.book.evaluate(self.cal, r, opt[0])[:2]):
            raise ValueError('alternative conflicts with published limits')
        # No price has been submitted. The inherited quote method will consume
        # this provisional slot once, after the final roster is available.
        self.agent.provisional[r.id] = opt
        self.audit.append((now, dc, jid, opt[0], False, False))
        return True


class ReslotMarket(RightsMarket):
    def __init__(self, c, seed, caps):
        super().__init__(c, seed, caps)
        self.alternatives = []

    def clear(self, job, choice, views, agents, calendars, lines):
        wrapped = [ReslotScreen(a, self.books[i], calendars[i], self.screens, self.alternatives)
                   if a.rights & {'reserve', 'quota'} else a for i, a in enumerate(agents)]
        # Use V5 matching directly so RightsMarket cannot add a second Screen.
        result = Market.clear(self, job, choice, views, wrapped, calendars, lines)
        w = result.winner
        if w and wrapped[w.seller] is not agents[w.seller]:
            for p in self.books[w.seller].commit(calendars[w.seller], result.request, w.start):
                self.sales.append((views[w.seller].now, w.seller, job.id, *p))
        return result


class ReslotReplay(Replay):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.market = ReslotMarket(self.c, self.market.seed, self.hw[2])
