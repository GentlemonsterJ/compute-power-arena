"""Financial entries are timestamped at the economic event. This code cannot influence decisions."""
from execute import np,pd,C,spread,power_data,p2p
def account(hw,g,alljobs,plans,meta):
    idle,beta,cap=hw
    N=len(plans);H=N+C['tail'];ticks=H*4
    j=alljobs[alljobs.arrival>=0].copy()
    assert j.job_id.is_unique and len(j)>0
    assert (j.hard<H).all()
    success=j.status!='terminated'
    ok=j.status=='on_time'
    started=alljobs.dropna(subset=['start'])
    assert (started.start>=started.ready).all() and (started.end<=started.hard+1e-8).all()
    assert (j.payment==j.contract*j.unit_price*success).all()
    np.testing.assert_allclose(j.fine,np.where(success,np.maximum(0,j.settled-j.due)*j.delay_penalty_rate,j.termination_penalty))
    np.testing.assert_allclose(started.end,np.minimum(started.start+started.actual,started.hard))
    assert np.all(j.termination_penalty>=j.delay_penalty_rate*(j.hard-j.due)-1e-7)
    assert (j.outsourced==(j.executor!=j.owner)).all() and j.loc[j.outsourced,'transferable'].all()
    if meta['method']!='P2P-CSM':assert not j.outsourced.any()
    def phys(k):
        x=started[ started.executor==k ]
        times=np.r_[x.start,x.end]
        i=np.lexsort((np.r_[np.ones(len(x)),-np.ones(len(x))],times))
        occ=np.cumsum(np.r_[np.ones(len(x)),-np.ones(len(x))][i])
        assert not len(occ) or (occ.min()>=0 and occ.max()<=cap[k])
        return spread(x.start.to_numpy()*4,x.end.to_numpy()*4,ticks)
    occ=np.column_stack([phys(k) for k in range(4)])
    assert np.min(occ)>=-1.e-7 and np.max(occ-cap)<=1.e-7
    power=idle+beta*occ
    data=power_data()[meta['offset']*4:meta['offset']*4+ticks]
    d,p=data.T
    meter=g.clear(power,d,p)
    def ashr(z):return z.reshape((H,4)+z.shape[1:])
    def mean(z):return ashr(z).mean(1)
    def series(key):return np.stack([r[key] for r in plans])
    def zero_tail(z):return np.concatenate((z,np.zeros((H-N,)+z.shape[1:])))
    def na_tail(z):return np.concatenate((z,np.full((H-N,)+z.shape[1:],np.nan)))
    plan_f=g.clear(series('x')[:,0],series('forecast_demand')[:,0],series('forecast_price')[:,0])
    ph=plan_f['ratio']
    assert (meter['actual_ratio']<1+1e-7).all()
    pwr=power.sum(1)
    t1,t2=mean(occ),mean(power)
    nt=np.arange(H)
    rows=dict(**meta,round=nt+1,phase=np.where(nt<N,'test','tail'))
    site=dict(**{k:np.repeat(v,4) if isinstance(v,np.ndarray) else v for k,v in rows.items()})
    site.update(dc=np.tile(np.arange(1,5),H),capacity=np.tile(cap,H))
    def store(key,z,market=True):
        site[key]=z.ravel()
        if market:rows[key]=z.sum(axis=1)
    def entry(col,who,amount=1):
        stamps=j[col].fillna(-1).to_numpy()
        mask=(stamps>=0)&(stamps<H)
        sums=np.zeros((H,4))
        np.add.at(sums,(np.floor(stamps[mask]).astype(int),j[who].to_numpy()[mask]),np.broadcast_to(np.asarray(amount),len(j))[mask])
        return sums
    own='owner';ex='executor'
    store('arrivals',entry('arrival',own))
    store('started',entry('start',ex))
    store('completed',entry('settled',own,success))
    store('ontime',entry('settled',own,ok))
    store('failed',entry('settled',own,~success))
    store('ref_h',entry('arrival',own,j.actual))
    store('ontime_h',entry('settled',own,j.actual*ok))
    store('sent',entry('arrival',own,j.outsourced),False)
    store('received',entry('arrival',ex,j.outsourced),False)
    rows['trades']=entry('arrival',own,j.outsourced).sum(1)
    rows['assigned_h']=entry('arrival',own,j.est*j.outsourced).sum(1)
    signed=np.maximum(p2p.matrix(series('w')[:,0]),0)
    store('plan_buy_h',zero_tail(signed.sum(2)),False)
    store('plan_sell_h',zero_tail(signed.sum(1)),False)
    store('assigned_buy_h',zero_tail(series('assigned').sum(2)),False)
    store('assigned_sell_h',zero_tail(series('assigned').sum(1)),False)
    rows['plan_trade_h']=zero_tail(signed.sum((1,2)))
    np.testing.assert_allclose(rows['assigned_h'][:N],series('assigned').sum((1,2)),atol=1e-7)
    store('planned_shift_h',zero_tail(series('shift')[:,0]))
    store('deferred',entry('arrival',own,j.delay))
    # Opening physical state at t-, including warm-up residuals; intervals ending at t are carried to t-.
    def at_boundary(a,b):
        r=np.zeros((H+1,4))
        for u,sign in [(a,1),(b,-1)]:
            idx=(np.floor(u.to_numpy()).astype(int)+1).clip(0,H)
            np.add.at(r,(idx,alljobs.executor.to_numpy()),sign)
        return r.cumsum(0)[:H]
    end=alljobs.end.fillna(alljobs.settled)
    launched=alljobs.start.fillna(alljobs.settled)
    store('backlog',at_boundary(alljobs.arrival,launched))
    store('running',at_boundary(launched,end))
    store('busy_h',t1)
    store('util_pct',100*t1/cap,False)
    rows['util_pct']=100*t1.sum(1)/sum(cap)
    store('power_mw',t2,False)
    store('plan_mw',na_tail(series('x')[:,0]),False)
    store('expected_booked_h',na_tail(series('book')[:,0]))
    store('expected_new_h',na_tail(series('forecast_input')[:,0,:,0]))
    store('price',mean(meter['price']),False)
    store('decision_price',na_tail(series('lam')[:,0]),False)
    rows['price']=mean(meter['price']).mean(1)
    rows['base_price']=mean(p)
    rows['price_spread']=mean(np.ptp(meter['price'],axis=1))
    rows['peak_mw']=ashr(pwr+meter['base']).max(1)
    rows['dc_peak_mw']=ashr(pwr).max(1)
    rows['max_line_pct']=ashr(meter['actual_ratio']).max((1,2))*100
    rows['backup_mwh']=mean(meter['backup'])
    rows['plan_line_pct']=na_tail(100*ph.max(1))
    rows['plan_over_pct']=na_tail(100*(ph>1+1.e-8).mean(1))
    rows['pre_backup_max_pct']=ashr(meter['ratio']).max((1,2))*100
    rows['actual_over_pct']=100*(ashr(meter['actual_ratio'])>1+1.e-8).mean((1,2))
    rows['energy_mwh']=mean(pwr)
    for key in ('inner','outer','cycle','solver_s','gap'):rows[key]=na_tail(series(key))
    rows['converged']=na_tail(series('ok').astype(int))
    cash={'revenue':entry('arrival',own,j.customer),'sold':entry('settled',ex,j.payment),
          'bought':entry('settled',own,j.payment),'fines':entry('settled',own,j.fine),
          'transfer':entry('arrival',own,j.transfer),'electricity':mean(power*meter['price'])}
    for col,val in cash.items():store(col,val)
    profit=cash['revenue']+cash['sold']-cash['bought']-cash['fines']-cash['transfer']-cash['electricity']
    store('profit',profit);store('cumulative_profit',profit.cumsum(axis=0))
    np.testing.assert_allclose(rows['sold'],rows['bought'],atol=1e-8)
    np.testing.assert_allclose(rows['profit'].sum(),j.customer.sum()-j.fine.sum()-j.transfer.sum()-cash['electricity'].sum(),atol=1e-7)
    assert sum(rows['completed'])+sum(rows['failed'])==len(j)
    mr=pd.DataFrame(rows);sc=pd.DataFrame(site)
    for frame in (mr,sc):
        for x in ('arrivals','started','completed','ontime','failed','backlog','running','deferred','sent','received','trades'):
            if x in frame:frame[x]=frame[x].astype(int)
    meters=dict(meter_mw=power,occupancy=occ,external=data,**meter,plan_ratio=ph)
    return mr,sc,meters
