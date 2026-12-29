"""External customers have no DC index. No simulator state is shared with pricing policies."""
from dataclasses import replace
from math import isfinite

import numpy as np
from arena_v1.market import choose
from arena_v5.calendar_ops import Calendar
from arena_v5.engine import State
from arena_v5.market import answer, keyed_rng, valid_offer
from arena_v5.protocol import Request, Notice
from arena_v6.rights import Replay, Screen

PUBLIC=-1

def partition(x,seed,offset):
    """Frozen evaluation treatment. Never read workloads, prices, arrival magnitudes or budgets."""
    live=x.loc[x.arrival>=0,['job_id','owner']]
    rand=np.random.default_rng([seed,offset,503042])
    order=rand.permutation(4)
    # Choose floor(N/2) public jobs. Keep the local distribution balanced to one order.
    n=len(live)
    keep=np.full(4,(n+1)//8)
    need=(n+1)//2-sum(keep)
    for dc in order:
        if need and (live.owner==dc).sum()>keep[dc]:
            keep[dc]+=1
            need-=1
    result=set()
    for i in range(4):
        ids=sorted(live.loc[live.owner==i,'job_id'].map(str))
        result.update(rand.permutation(ids)[keep[i]:].tolist())
    assert not need and len(result)==n//2
    return frozenset(result)

def award(offers,budget,seed,jid,digits):
    """All quotes are AUD per contracted GPU hour. Customer reserve is in AUD."""
    if not offers:return None,None
    low=min(round(t.payment,digits) for t in offers)
    if low>round(budget,digits):return None,low
    return choose(tuple(t for t in offers if round(t.payment,digits)==low),keyed_rng(seed,jid)),low

class PublicReplay(Replay):
    def __init__(self,*args,public_ids,**kwargs):
        super().__init__(*args,**kwargs)
        self.public_ids=public_ids
        if self.c['booking_mode']!='firm':raise ValueError('firm bookings required')
        assert all(self.orders[k].arrival>=0 for k in public_ids)

    def view(self,i):
        v=super().view(i)
        # The quota ledger already contains public sales; do not count these again
        # as local demand or allow a unilateral batch edit of a signed start.
        if not any(w.id in self.public_ids for w in v.work):return v
        return replace(v,work=tuple(replace(w,firm=True) if w.id in self.public_ids else w for w in v.work))

    def enter(self,j):
        if j.id not in self.public_ids:
            return super().enter(j)
        if j.id in self.state or j.id in self.market.seen:raise ValueError('repeat auction')
        self.market.seen.add(j.id)
        # Customer chooses the initial site. No DC-to-DC data path or inquiry fee.
        req=Request(j.id,PUBLIC,j.model,j.gpu,j.cpu,j.est,j.reserve,j.hours,
                    self.now,0.,j.due,j.due,j.hard,0.,j.input_gb,j.output_gb,j.samples)
        views=[self.view(i) for i in range(4)]
        sellers=[Screen(a,self.market.books[i],self.cal[i],self.market.screens) for i,a in enumerate(self.agents)]
        roster=tuple(i for i,s in enumerate(sellers) if views[i].model==req.model and answer(s.register(views[i],req)))
        sealed={i:sellers[i].quote(views[i],req,roster) for i in roster}
        valid=[];private=[]
        for i,v in enumerate(views):
            offer,why=valid_offer(sealed[i],req,i,j,self.cal[i],self.c) if i in roster else (None,'pass')
            if offer and v.firm_guard is not None and not Calendar(v.capacity,v.cpu_capacity,v.firm_guard).fits(
                    offer.start,j.hard,j.gpu,j.cpu):
                offer,why=None,'firm_conflict'
            if offer:valid.append(offer)
            private.append((i,why,offer))
        w,best=award(valid,j.customer,self.market.seed,j.id,self.c['tie_decimals_aud'])
        winner=w.seller if w else None
        notice=Notice(j.id,self.now,PUBLIC,roster,winner,w.unit if w and self.c['public_prices'] else None,
                      w.start if w and self.c['public_start'] else None)
        self.tape.append(notice)
        for i,why,t in private:
            sellers[i].notice(notice,sealed.get(i))
            self.bids.append((j.id,PUBLIC,i,why,t.unit if t else None,t.start if t else None,t.finish if t else None,
                              t.cost if t else None,winner==i,t.booking if t else None))
        if w:
            k=w.seller
            for p in self.market.books[k].commit(self.cal[k],req,w.start):
                self.market.sales.append((self.now,k,j.id,*p))
            signed=replace(j,owner=k,customer=w.payment,mobile=False)
            s=State(signed,k,self.now,w.start,unit_price=w.unit,booking=w.booking)
            self.state[j.id]=s
            self.new_orders.append(s)
            self.book_cash(k,'revenue',w.payment,j.id)
            self.pending[k][j.id]=s
            self.push(j.hard,'hard',j.id)
            self.put(s,w.start)
            self.movement(s,'public_contract')
            if s.booked==self.now:self.start(s)
            reason='awarded'
        else:
            reason='over_budget' if valid else ('no_bids' if roster else 'no_registration')
            s=State(replace(j,owner=PUBLIC,customer=0.),PUBLIC,self.now,None,
                    status='rejected',settled=self.now,booking='none')
            self.state[j.id]=s
        self.rounds.append((j.id,self.now,PUBLIC,None,True,None,None,len(roster),len(valid),best,s.ex,
                            reason,s.target,s.unit_price,j.hours,0.,None,None,'public',j.due,None,False,None,None,None))

    def settle_job(self,s,ok):
        super().settle_job(s,ok)
        if s.j.id in self.public_ids:
            # Public awards are customer contracts. They are not B2B sales.
            assert not s.firm and s.start is not None and s.end is not None
            if self.supply.rows and s.end<=self.supply.rows[-1]['closed_h']:
                self.deliver(s)
            else:
                self.waiting_receipts.append(s)

    def deliver(self,s):
        if s.j.id in self.public_ids:
            # Only the reward adapter needs cash received and the contractual deduction.
            # The original cash ledger has a single revenue and a single fine, no B2B transfer.
            s=replace(s,payment=s.j.customer,credit=s.fine)
        super().deliver(s)

    def tables(self):
        y=super().tables()
        j=y['jobs']
        j['frozen_owner']=j.owner
        j['budget']=j.customer
        j['public']=j.job_id.isin(self.public_ids)
        mask=j.public
        if not mask.any():return y
        j.loc[mask,'owner']=j.loc[mask,'executor']
        j.loc[mask,'customer']=j.loc[mask,'job_id'].map(lambda k:self.state[k].j.customer)
        return y
