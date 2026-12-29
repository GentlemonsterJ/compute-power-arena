"""One-step offline substitutions on FP public decision states. No rescheduling or earnings posted."""
from .experiment import HERE,v,plans,Site,GRID,ARMS,Pricing,ProcessPoolExecutor,mp,np,pd,deepcopy,as_completed,argparse,json
from arena_v6.half_market.market import award
from .pricing import encode
from collections import namedtuple
from hashlib import sha256
Bid=namedtuple('Bid','seller payment')

def evaluate(args):
    (window,layout,seed,ds,off),limit,arms=args
    base=HERE/'runs/A'/layout/f'{ds}_{off}'/str(seed)/'fp'
    q=pd.read_parquet(base/'quotes.parquet').query('public')
    f=pd.read_parquet(base/'feedback.parquet').query('public')
    j=pd.read_parquet(base/'jobs.parquet').set_index('job_id')
    visible=dict(retail=True,split=True)
    # The same 15 legal prices and distribution parameters as the FP reference.
    visible.update({k:w for k,w in v.CFG.items() if k not in {'arm','policies','policy','seeds','windows','allocation'}})
    sizes=q.groupby('job_id').size()
    keys=sorted(sizes[sizes>=2].index,key=lambda jid:sha256(f'{seed}|{jid}|v7'.encode()).digest())[:limit]
    rows=[]
    digits=visible['tie_decimals_aud']
    pool={i:{kind:Pricing(Site(i,'fp',deepcopy(visible),seed,deepcopy(v.PRICES)),kind,ds,off,seed)
             for kind in arms} for i in range(4)}
    state={}
    for i,agent in pool.items():
        fb=f[f.dc==i].sort_values('feedback_no')
        index=q[q.dc==i].set_index('job_id').action
        prior=list(fb.itertuples())
        n=0
        for t in q[(q.dc==i)&q.job_id.isin(keys)].sort_values('decision_no').itertuples():
            while n<int(t.updates):
                h=prior[n]
                assert h.time<=t.time and h.feedback_no==n+1
                if 'ewa' in agent:agent['ewa'].learning.update(int(index[h.job_id]),h.reward)
                n+=1
            observed=json.loads(t.observation)
            assert set(observed)=={'dc','roster','obs','slot'} and observed['dc']==i
            for arm,p in agent.items():
                ix,aux=p.decide(observed,t.draw)
                state[t.job_id,i,arm]=(GRID[ix],aux.get('llm_response',''))
    # Sealed rival bids and the customer's hidden budget only enter this second, offline phase.
    for jid in keys:
        a=q[q.job_id==jid].sort_values('dc')
        original={int(z.dc):z.unit_price for z in a.itertuples()}
        r=j.loc[jid]
        def clear(i,price):
            offers=[Bid(k,(price if k==i else b)*float(r.contract)*r.gpu_count) for k,b in original.items()]
            w,_=award(offers,float(r.budget),int(seed),jid,digits)
            return -1 if w is None else w.seller
        assert clear(-1,None)==r.owner
        for t in a.itertuples():
            gross=t.hours*t.retention
            base_profit=t.expected_margin if t.dc==r.owner else 0.
            for arm in arms:
                price,memo=state[jid,t.dc,arm]
                if arm=='fp':assert price==t.unit_price
                winner=clear(t.dc,price)
                gain=(price*gross-t.forecast_cost) if winner==t.dc else 0.
                rows.append(dict(window=window,layout=layout,seed=seed,job_id=jid,dc=t.dc+1,arm=arm,
                    time=t.time,original=t.unit_price,price=price,start=t.start,roster=t.roster,
                    original_winner=int(r.owner)+1,winner=winner+1,win=int(winner==t.dc),
                    changed=int(winner!=r.owner),new_price=int(price!=t.unit_price),
                    old_estimated_margin=base_profit,estimated_margin=gain,delta=gain-base_profit,
                    observation_sha256=sha256(t.observation.encode()).hexdigest(),response=memo))
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--limit',type=int,default=12)
    p.add_argument('--arms',nargs='+',default=list(ARMS))
    p.add_argument('--workers',type=int,default=16)
    p.add_argument('--name',default='single_step')
    args=p.parse_args()
    tasks=[(tuple(x),args.limit,args.arms) for x in plans('balanced').iloc[:,:5].to_numpy()]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('fork')) as pool:
        rows=[]
        for z in as_completed([pool.submit(evaluate,t) for t in tasks]):
            block=z.result();rows.extend(block);print('completed',len(block))
    df=pd.DataFrame(rows).sort_values(['window','seed','job_id','dc','arm'])
    assert len(df) and df.groupby(['window','seed','job_id','dc']).arm.nunique().eq(len(args.arms)).all()
    assert df.groupby(['window','seed','job_id','dc']).observation_sha256.nunique().eq(1).all()
    df.to_parquet(HERE/(args.name+'.parquet'),index=False)
    print(df.groupby('arm')[['changed','new_price','win','delta']].mean())
