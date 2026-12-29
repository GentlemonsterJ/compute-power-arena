"""Offline interventions on the same cold-start holdout. No counterfactual enters a live plan."""
import itertools,sys,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from inputs_sg import CFG,R,locked,capacity,data,grid
from clearing import plan
from sim import system,public,settle
from dispatch import Dispatch
G=CFG['game']
OUT=R/'game'

def policies(m):
    return ['base','cheap','timing'] if m=='ND' else ['base','ask','volume','cheap','timing']

def actions(m):
    return [(a,h) for a in ([0] if m=='ND' else G['actions']) for h in [1,0]]

def intervention(n,obs,access,timing,scenario,prices):
    # An operator only sees its own policy, the public forecast and clearing signals.
    peers=np.arange(n)!=obs
    f=np.ones((12,n))
    f[:,obs]=timing
    if scenario=='cheap':
        # Hold back additional demand in the lowest forecast price quartile.
        cheap=prices[1::2]<=np.quantile(prices,G['cheap_quantile'])
        f[np.ix_(cheap,peers)]=0
    if scenario=='timing':f[:,peers]=0
    return dict(access=np.where(peers,1.,access),
                flex=f,
                ask=peers*(G['ask_increment'] if scenario=='ask' else 0.),
                sellfactor=np.where(peers & (scenario=='volume'),G['sell_factor'],1.))

def runone(task):
    ds,tier,seed,method,obs,access,timing=task
    s=data(ds,seed,True);g=grid()
    base,pred=system(s,g);F=capacity(ds,tier)
    n=len(s.cap)
    const=public(s)
    key=dict(dataset=ds,tier=tier,seed=seed,method=method,dc=obs+1,action=f'A{int(access*100)}_T{timing}')
    rows=[];logs={}
    for scenario in policies(method):
        e=Dispatch(s,F);q=[]
        for t in range(0,s.T,24):
            sl=slice(t,t+24)
            forecast=s.forecast_price[sl]
            params=intervention(n,obs,access,timing,scenario,forecast)
            p=plan(g,const,e.booked(t),locked(e,t),s.prior[sl],pred[sl],forecast,F,method,params)
            e.allocate(t,p)
            q.append(p)
        r,c,j,z,d=settle(s,e,g,base,pred,method,q)
        if access==0:
            assert np.max(abs(z['w'][:,obs]))<1e-9 and c.buy_h[obs]+c.sell_h[obs]==0
        other=np.arange(n)!=obs
        cheap=np.concatenate([price<=np.quantile(price,G['cheap_quantile']) for price in s.forecast_price.reshape(-1,24)])
        vars_=dict(price=z['actual_rate'][:,obs],power=z['actual'][:,obs],available=F-z['actual'][:,other].sum(1),
            low_rivals=z['x'][:,other].sum(1)*cheap,
            delay=z['delay'][:,obs],loadplan=z['x'][:,obs],rights=z['confirmed'][:,obs],
            blocked=z['blocked_dc_h'][:,obs],offer=z['offer'][:,obs],
            agreement=z['w'][:,obs],upstream=z['shadow'])
        logs.update({scenario+'_'+k:v for k,v in vars_.items()})
        if scenario=='base':
            control=vars_
            prior=j
        stat=c.loc[obs]
        who=(j.owner==obs+1).to_numpy()
        record=dict(**key,scenario=scenario,access=access,timing=timing,
                    **stat[['profit','fines','electricity','sold','purchased','sell_h','buy_h','transfer','customer']].to_dict(),
                    mean_tariff=vars_['price'].mean(),max_tariff=vars_['price'].max(),
                    price_bill=-np.dot(vars_['price']-control['price'],vars_['power']),
                    use_bill=-np.dot(control['price'],vars_['power']-control['power']),
                    active_h=vars_['delay'].sum(),waiting_h=vars_['blocked'].sum(),
                    actual_busy=z['busy'][:,obs].sum(),changed_location_pct=100*(j.executor[who]!=prior.executor[who]).mean(),
                    changed_start_pct=100*(~np.isclose(j.start[who],prior.start[who],rtol=0,atol=1e-8,equal_nan=True)).mean(),
                    failed_days=r['failed_days'],observed_orders=int(who.sum()))
        for k,y in vars_.items():
            record[k+'_mae']=np.mean(abs(y-control[k]))
            record[k+'_l1']=np.sum(abs(y-control[k]))
        rows.append(record)
    # Raw paired decisions and hourly meter values. Job ledgers of main experiments are separate.
    folder=OUT/ds/str(seed)/method
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/f"DC{obs+1}_{key['action']}.npz",**logs)
    return rows

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    tasks=[(ds,tier,seed,m,i,a,h) for ds,tier,seed,m,i in itertools.product(CFG['datasets'],G['tiers'],CFG['seeds'],
           G['methods'],range(CFG['N'])) for a,h in actions(m)]
    tasks.sort(key=lambda t:(t[0],t[3]!='S4'))
    t=time.time()
    rows=[]
    with ProcessPoolExecutor(max_workers=CFG['workers']) as pool:
        for i,v in enumerate(pool.map(runone,tasks)):
            rows+=v
            if i%20==19:print(i+1,len(tasks),round(time.time()-t,2),flush=True)
    df=pd.DataFrame(rows)
    ctr=pd.read_csv(R/'holdout_centers.csv')
    a=df[(df.timing==1)&(df.scenario=='base')&((df.access==1)|(df.method=='ND'))]
    fk=['dataset','tier','method','seed','dc']
    ref=ctr.merge(a,on=fk,suffixes=['','_game'],validate='one_to_one')
    assert len(a)==len(ref)
    np.testing.assert_allclose(ref.profit,ref.profit_game,atol=1e-7)
    df.to_csv(R/('game_pilot_23.csv' if OUT.name=='pilot' else 'game_raw.csv'),index=False)
    print(len(df),'replays and',len(ref),'original-policy checks',flush=True)
if __name__=='__main__':main()
