"""V7-B extensions. Only the site's observation, public tape and own sales enter this module.

The operating head is separate from the public price policy and the shared B2B
price policy. It proposes an action. V6 still validates and commits that action.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import replace
from math import exp, isfinite, log1p
from pathlib import Path

import numpy as np
from arena_v5.calendar_ops import Calendar
from arena_v5.policies import Rule, best_choice, menu
from arena_v5.risk import buyer_cost
from arena_v6.batch import _booked_cost, propose_batch
from arena_v6.half_pricing.terms import CustomerRequest, Site
from arena_v6.rights import Account, Limit, Manager, Plan


def _json(obj):
    return json.dumps(obj, separators=(',', ':'), allow_nan=False, default=lambda x: x.item())


def _balance(ledger):
    plus = {'revenue', 'sold', 'credit_in'}
    return float(sum(v if k in plus else -v for k, v in ledger))


def _state(v, job):
    # No order identifier, other site's calendar, budget of a public order, or
    # contemporaneous rival action. Price vector contains forecasts only.
    prints = [n.price for n in v.notices if n.price is not None]
    state = dict(capacity=int(v.capacity), free_gpu=int(v.free_gpu),
                 demand24=round(v.recent_demand, 3), price=round(v.prices[0], 3),
                 min_price=round(min(v.prices), 3), queue=sum(w.start is None for w in v.work),
                 market_price=round(sum(prints)/len(prints), 4) if prints else None,
                 mean_entries=round(sum(len(n.registered) for n in v.notices)/max(1,len(v.notices)), 2))
    if job is not None:
        state.update(hours=round(job.hours, 4), est_h=round(job.est, 4),
                     due_in_h=round(job.due-v.now, 4), hard_in_h=round(job.hard-v.now, 4))
    return state


def _features(s, choices):
    """One shared observation and one variable-size legal menu, no padded actions."""
    cap = s['capacity']
    context = [1., s['free_gpu']/cap, s['demand24']/(24*cap), s['queue']/cap,
               s['price']/200, (s['price']-s['min_price'])/200,
               s['mean_entries']/4, s['market_price'] or 0., s.get('est_h',0.)/24,
               s.get('due_in_h',0.)/24, log1p(s.get('hours',0.))/4]
    options = []
    for o in choices:
        cost = o.get('cost',0.)
        options.append([float(o['action'] in ('ask','bid','accept','shift')),
                        float(o.get('wait_h') or 0.)/24, np.arcsinh(cost)/3,
                        o.get('retained',0.), o.get('keep_gpu',0.)/cap,
                        o.get('sell_h',0.)/(4*cap), o.get('gain',0.)])
    # Interactions let each stage learn, e.g., whether to enter at high load.
    return np.einsum('ij,k->ijk', options, context).reshape(len(choices),-1).clip(-5,5)


class Operations:
    """Independent staged contextual policy. Fit only on completed training replays.

    RL is a V7 extension, not an algorithm attributed to the price-policy papers.
    Masked conditional softmax, Monte Carlo score-function update per stage.
    The baseline and reward scaling are computed within a training episode.
    """
    def __init__(self, kind, seed, train=False, *, learning_rate=.12, discount_h=12.):
        if kind not in ('rule','rl','llm') or (train and kind!='rl'):
            raise ValueError('unsupported operation policy or training mode')
        self.kind, self.seed, self.train = kind, int(seed), train
        self.lr, self.discount_h = float(learning_rate),float(discount_h)
        if not (0 < self.lr <= 1 and self.discount_h > 0):
            raise ValueError('invalid operating policy hyperparameters')
        self.weights = {}
        self.episodes = 0
        self.dc = None
        self.records = []
        self._scores = {}
        self._finished = False

    def begin(self, dc):
        if self.dc is not None and self.dc != dc:
            raise ValueError('one operating policy per DC')
        if self.records and not self._finished:
            raise RuntimeError('settle previous episode before reuse')
        self.dc = int(dc)
        self.records, self._scores, self._finished = [], {}, False
        self.rng = np.random.default_rng([self.seed, self.dc, self.episodes, 70183])

    def decide(self, stage, v, job, choices, ref, **extra):
        if v.dc != self.dc or self._finished or not 0<=ref<len(choices):
            raise ValueError('invalid operating decision')
        s = _state(v,job)
        s.update(extra)
        probs = None
        meta = {}
        source = self.kind
        if len(choices)==1:
            i,source = 0,'forced'
        elif self.kind=='rule':
            i = ref
        elif self.kind=='llm':
            from arena_v7.llm_client import choose
            result = choose(stage,s,choices)
            i = result['index']
            probs = result.get('probabilities')
            meta = {k:result[k] for k in ('tokens','legal_mass','prompt_sha256') if k in result}
        else:
            x = _features(s,choices)
            theta = self.weights.get(stage,np.zeros(x.shape[1]))
            logits = x @ theta
            p = np.exp(logits-logits.max())
            p /= p.sum()
            i = int(self.rng.choice(len(choices),p=p)) if self.train else int(np.argmax(p))
            if self.train:
                self._scores[len(self.records)] = x[i] - p @ x
            probs = p.tolist()
        if isinstance(i,bool) or not isinstance(i,int) or not 0<=i<len(choices):
            raise ValueError('action outside legal menu')
        self.records.append(dict(time=v.now, dc=v.dc, job_id=job.id if job is not None else None,
            stage=stage,kind=self.kind,train=self.train,n_options=len(choices),index=i,
            reference_index=int(ref),action=choices[i]['action'],source=source,observation=_json(s),
            options=_json(choices), probabilities=_json(probs),profit_before=_balance(v.own_ledger),**meta))
        return i

    def finish(self,profit):
        """Close delayed own-account rewards, including final meter and SLA charges."""
        if self._finished or not isfinite(profit):
            raise ValueError('episode already settled or invalid settlement')
        future = 0.
        next_profit = float(profit)
        batch = defaultdict(list)
        for i in range(len(self.records)-1,-1,-1):
            r = self.records[i]
            delta = next_profit-r['profit_before']
            dt = self.records[i+1]['time']-r['time'] if i+1<len(self.records) else 0.
            if dt < 0:
                raise ValueError('backwards event clock')
            future = delta + exp(-dt/self.discount_h)*future
            r.update(reward=delta, return_aud=float(profit)-r['profit_before'], discounted_return=future)
            next_profit = r['profit_before']
            if i in self._scores:
                batch[r['stage']].append((self._scores[i],future))
        norm = []
        if self.train:
            for stage, rows in batch.items():
                score, value = map(np.asarray,zip(*rows))
                advantage = value-value.mean() if len(value)>1 else value
                gradient = score.T @ (advantage/max(1.,value.std()))/len(rows)
                length = float(np.linalg.norm(gradient))
                norm.append(length)
                self.weights[stage] = self.weights.get(stage,0.) + self.lr*gradient/max(1.,length)
            self.episodes += 1
        self._finished = True
        self._scores.clear()
        return dict(profit=float(profit),steps=len(self.records),choices=sum(r['n_options']>1 for r in self.records),
                    updates=len(norm),grad_norm=float(np.linalg.norm(norm)),episodes=self.episodes)

    def save(self,path):
        path = Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(_json(dict(version=1,dc=self.dc,episodes=self.episodes,lr=self.lr,
                                   discount_h=self.discount_h,weights={s:w.tolist() for s,w in self.weights.items()})))

    def load(self,path):
        obj = json.loads(Path(path).read_text())
        if obj['version']!=1 or self.kind!='rl' or self.dc not in (None,obj['dc']):
            raise ValueError('incompatible operation checkpoint')
        self.dc,self.episodes = obj['dc'],int(obj['episodes'])
        self.lr,self.discount_h = obj['lr'],obj['discount_h']
        self.weights = {s:np.asarray(w,float) for s,w in obj['weights'].items()}
        if any(w.shape!=(77,) or not np.isfinite(w).all() for w in self.weights.values()):
            raise ValueError('corrupt operation checkpoint')
        return self


def _slots(rows):
    """Retain minimum expected cost, earliest and latest distinct feasible slots."""
    if not rows:
        return []
    best = min(rows,key=lambda x:(round(x[1],10),x[0]))
    result = []
    for row in [best,rows[0],rows[-1]]:
        if not any(abs(row[0]-r[0])<1e-8 for r in result):
            result.append(row)
    return result


class _Bridge:
    """One owner's private operation state for both its public and B2B channels."""
    def __init__(self,site,ops):
        self.site,self.ops = site,ops
        self.book = None
        self.pending = {}

    def dispatch(self,v,j):
        a = self.site
        d = Rule.dispatch(a,v,j)
        opts = _slots(menu(v,j,a.c)) or [(None,j.termination)]
        prob = (a.c['prior_trials']*a.c['prior_success']+a.success)/(a.c['prior_trials']+a.queries)
        actions, choices = [],[]
        for t, cost in opts:
            if t is None or t+j.est>j.due:
                cost = min(cost,j.termination)
            est = d.expected+(1-prob)*(cost-d.fallback)
            for ask in ([False,True] if j.mobile else [False]):
                choices.append(dict(action='ask' if ask else 'local',wait_h=None if t is None else t-v.now,
                                    cost=round(est if ask else cost,6)))
                actions.append(replace(d,start=t,ask=ask,fallback=cost,expected=est))
        i = self.ops.decide('owner_dispatch',v,j,choices,int(d.ask),
                            termination=round(j.termination,4),ask_fee=a.c['auction_cost'])
        return actions[i]

    def accept(self,v,j,d,proposals,best):
        a = self.site
        cost = best.cost
        if a.c['risk_mode']=='risk':
            cost = buyer_cost(j,best.finish,best.payment,best.transfer,a.c)[0]
        n = a.c['tie_decimals_aud']
        ref = int(round(cost,n)<round(d.fallback,n))
        choices = [dict(action='fallback',cost=round(d.fallback,6)),dict(action='accept',cost=round(cost,6))]
        i = self.ops.decide('owner_accept',v,j,choices,ref,eta_h=round(best.finish-v.now,4))
        if i:
            a.pending_eta[j.id]=best.finish-v.now-j.est
        return bool(i)

    def plan(self,v,sold):
        a = self.site
        baseline = Manager.propose_plan(a,v,sold)
        width = a.c['block_h']
        cap = width*v.capacity
        plans,choices=[],[]
        # Change just the reservation or the quota, or retain the V6 joint profile.
        for label in ('reference','release','reserve','expand','reduce'):
            limits=[]
            for k,z in enumerate(baseline.limits,baseline.first):
                keep,h = z.keep,z.sell_h
                if label=='release': keep=0
                if label=='reserve': keep=min(v.capacity,keep+max(1,round(.1*v.capacity)))
                if label=='expand': h=cap
                if label=='reduce': h=(h+sold.get(k,0.))*.5
                limits.append(Limit(keep,h))
            plan=Plan(baseline.first,tuple(limits))
            if plan not in plans:
                plans.append(plan)
                choices.append(dict(action=label,keep_gpu=limits[0].keep,sell_h=round(limits[0].sell_h,4),
                                    future_mean_h=round(float(np.mean([z.sell_h for z in limits[1:]])),4)))
        i = self.ops.decide('sales_plan',v,None,choices,0,sold_h=round(sold.get(baseline.first,0.),4))
        self.book = Account(v.capacity,width)
        self.book.sold = dict(sold)
        self.book.publish(v.now,plans[i])
        return plans[i]

    def revise(self,v):
        moves = propose_batch(v,self.site.c)
        if not moves:return ()
        jobs = {w.id:w for w in v.work}
        def cost(w):return _booked_cost(v,w,self.site.c)
        gain = sum(cost(jobs[j])-cost(replace(jobs[j],booked=t)) for j,t in moves)
        choices=[dict(action='keep',gain=0.),dict(action='shift',gain=round(gain,7))]
        i = self.ops.decide('reschedule',v,None,choices,1,jobs=len(moves))
        return moves if i else ()

    def register(self,a,v,r):
        # V6's eligibility score supplies the rule reference. Its provisional
        # booking is erased before the policy selects an alternative.
        public = isinstance(r,CustomerRequest)
        permit = Site.register(a,v,r)
        old = a.provisional.pop(r.id,None)
        if public:
            row = a.assessments[-1]
            a.risk_pending.pop(r.id,None)
            slots = menu(v,r,dict(a.c,risk_mode='off'),remote=True) if row['n_slots'] else ()
            retain = r.rules.retention([t for t,c in slots],r.samples,r.due,r.hard) if slots else ()
            candidates = [(t,float(c/f),c,float(f)) for (t,c),f in zip(slots,retain) if f>1e-9]
        else:
            slots = menu(v,r,a.c,remote=True)
            candidates = [(t,c,c,None) for t,c in slots if isfinite(c)]
        cal = Calendar(v.capacity,v.cpu_capacity,v.slots)
        # Mirror only the site's own published sales and commitments. The
        # authoritative external screen still checks and commits all offers.
        legal = [x for x in candidates if not any(self.book.evaluate(cal,r,x[0])[:2])]
        selected = _slots(legal)
        choices = [dict(action='pass')]
        ref = 0
        for t,c,base,net in selected:
            choices.append(dict(action='bid',wait_h=t-v.now,cost=round(c,6),retained=net if public else 0.))
            if permit and abs(t-old[0])<1e-8:
                ref = len(choices)-1
        i = self.ops.decide('public_entry' if public else 'b2b_entry',v,r,choices,ref,
                            **(dict(late_frac_h=r.rules.late_per_hour,fail_frac=r.rules.termination)
                               if public else dict(return_h=round(r.return_h,5))))
        if not i:
            if public and selected:row['reason']='policy_pass'
            elif public and candidates:row['reason']='reserve_or_quota'
            return False
        t,c,base,net = selected[i-1]
        a.provisional[r.id]=(t,c,'firm')
        if public:
            row.update(start=t,forecast_cost=base,retention=net,break_even=c/r.hours,reason='submitted_to_screen')
            a.risk_pending[r.id]=row
        self.pending[r.id] = self.book.evaluate(cal,r,t)[2]
        return True

    def notified(self,notice):
        charges = self.pending.pop(notice.id,None)
        if notice.winner==self.site.dc:
            if charges is None:raise RuntimeError('unregistered sale')
            for k,h,before,limit in charges:
                self.book.sold[k] = before+h


def attach(site,ops):
    """Bind one extension to a newly built site after installing its public pricer."""
    if not site.public or site.c['booking_mode']!='firm' or not site.c['disclose']:
        raise ValueError('V7-B requires full public terms and firm bookings')
    if hasattr(site,'operations'):
        raise ValueError('already attached')
    ops.begin(site.dc)
    bridge = _Bridge(site,ops)
    site.operations = ops
    site.dispatch = bridge.dispatch
    site.accept = bridge.accept
    site.propose_plan = bridge.plan
    site.revise_many = bridge.revise
    def channel(a):
        original_notice = a.notice
        def notice(outcome,own):
            bridge.notified(outcome)
            original_notice(outcome,own)
        a.register = lambda v,r: bridge.register(a,v,r)
        a.notice = notice
    channel(site)
    channel(site.public)
    return site
