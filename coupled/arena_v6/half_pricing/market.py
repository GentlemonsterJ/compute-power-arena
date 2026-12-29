"""New public offers and signed customer terms. Local outsourcing stays on V6."""
from collections import deque
from dataclasses import replace
from arena_v5.calendar_ops import Calendar
from arena_v5.market import answer,valid_offer
from arena_v5.protocol import Notice,Request
from arena_v5.engine import State
from arena_v6.rights import Screen
from arena_v6.half_market.market import PublicReplay,award,PUBLIC
from .terms import Rules,CustomerRequest

class CustomerReplay(PublicReplay):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.sellers=[a.public for a in self.agents] if self.c['split'] else self.agents
        self.customer_tape=deque(maxlen=self.tape.maxlen) if self.c['split'] else self.tape
        for a in self.sellers:
            a.rights=self.agents[a.dc].rights

    def enter(self,j):
        if j.id not in self.public_ids:return super().enter(j)
        if j.id in self.state or j.id in self.market.seen:raise ValueError('repeat auction')
        self.market.seen.add(j.id)
        rules=Rules.from_budget(j)
        args=(j.id,PUBLIC,j.model,j.gpu,j.cpu,j.est,j.reserve,j.hours,self.now,0.,j.due,j.due,j.hard,
              0.,j.input_gb,j.output_gb,j.samples)
        req=CustomerRequest(*args,rules=rules) if self.c['disclose'] else Request(*args)
        history=tuple(self.customer_tape)
        views=[replace(self.view(i),notices=history) for i in range(4)]
        sellers=[Screen(a,self.market.books[i],self.cal[i],self.market.screens) for i,a in enumerate(self.sellers)]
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
        self.customer_tape.append(notice)
        for i,why,t in private:
            sellers[i].notice(notice,sealed.get(i))
            self.bids.append((j.id,PUBLIC,i,why,t.unit if t else None,t.start if t else None,t.finish if t else None,
                              t.cost if t else None,winner==i,t.booking if t else None))
        if w:
            k=w.seller
            for p in self.market.books[k].commit(self.cal[k],req,w.start):
                self.market.sales.append((self.now,k,j.id,*p))
            signed=rules.sign(j,w) if self.c["scaled_sla"] else replace(j,owner=k,customer=w.payment,mobile=False)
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

    def tables(self):
        y=super().tables()
        j=y['jobs']
        winners=j.public & j.owner.ge(0)
        if winners.any():
            for key,attr in [('delay_penalty_rate','late_rate'),('termination_penalty','termination')]:
                j.loc[winners,key]=[getattr(self.state[uid].j,attr) for uid in j.loc[winners,'job_id']]
        return y
