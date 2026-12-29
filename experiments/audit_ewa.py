"""Independently verify feedback, strategy state, hypothetical pricing and market accounting."""
from experiments.ewa import (B,C,V,SPEC,ROOT,RUNS,ROLES,COEF,names,times,dump,sha)
from experiments.audit_five import audit_pair,check,close
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import json, argparse, multiprocessing as mp

def tie_index(ids,rounds,seed,count):
    # Reproduce the existing C++ minstd_rand and libstdc++ uniform_int_distribution.
    with np.errstate(over='ignore'):
        k=np.uint64((seed*0x9e3779b97f4a7c15)%(1<<64))+ids.astype('uint64')*np.uint64(0xbf58476d1ce4e5b9)+rounds.astype('uint64')
    z=((k^(k>>32))%2147483647).astype('int64')
    z[z==0]=1
    for _ in range(5):z=z*48271%2147483647
    step=2147483645//count
    bad=z-1>=step*count
    while bad.any():
        z[bad]=z[bad]*48271%2147483647
        bad=z-1>=step*count
    return (z-1)//step

def independent_alt(bids,dc,log,seed):
    others=np.delete(bids,dc,axis=1)
    best=others.min(axis=1)
    c=log.market_price.values[:,None]*COEF
    wins=c<best[:,None]
    i,j=np.where(c==best[:,None])
    if len(i):
        tied=others[i]==best[i,None]
        ix=tie_index(log.row_id.values[i],log['round'].values[i],seed,tied.sum(axis=1)+1)
        wins[i,j]=ix==tied[:,:dc].sum(axis=1)
    pi=np.where(wins,(np.minimum(best,log.market_price.values)-log.expected_penalty.values)[:,None],0.)
    pi[np.arange(len(log)),log.choice.values]=0
    return pi

def verify_learning(name,seed,m,row,chosen):
    delta,role=RUNS[m];roles=ROLES[role]
    file=ROOT/name/'learning'/str(seed)/(m+'.parquet')
    check(sha(file)==row.learning_sha256,'learning hash')
    b=pd.read_parquet(ROOT/name/'orders'/str(seed)/(m+'.parquet'),use_threads=False)
    z=pd.read_parquet(file,use_threads=False)
    check(len(z)==row.eligible and b.attempts.sum()==row.attempts,'record counts')
    check((z.feedback_s.diff().dropna()>=0),'chronology')
    check(set(z.dc)=={i for i,x in enumerate(roles) if x=='E'},'wrong learning agents')
    start,cut,end=times(name)
    quotes=b[[f'bid_dc{j}' for j in range(4)]].fillna(np.inf).values
    summary=[]
    for dc,x in z.groupby('dc',sort=False):
        ids=x.row_id.values
        n=len(ids)
        a=np.arange(n)
        check(np.array_equal(np.sort(ids),np.where(np.isfinite(quotes[:,dc]))[0]),'eligible actions')
        check(np.array_equal(np.sort(x.decision),a+1),'decision sequence')
        check(np.array_equal(x['update'],a+1),'feedback sequence')
        check((x.bid_s.values[np.argsort(x.decision.values)][1:]>=x.bid_s.values[np.argsort(x.decision.values)][:-1]),'decision times')
        check(x.bid_s.values==b.last_bid_s.values[ids],'bid time')
        check(x.seen_updates.values<=a,'future feedback')
        # All earlier feedback is visible, all later feedback is hidden.
        seen=x.seen_updates.values
        check((seen>=np.searchsorted(x.feedback_s.values,x.bid_s.values,side='left'))&
              (seen<=np.searchsorted(x.feedback_s.values,x.bid_s.values,side='right')),'as-of state')
        check(x['round'].values==b.attempts.values[ids]-1,'round id')
        check(x.expected_penalty<x.market_price,'lost eligibility')
        check(x.winner.values==b.winner.values[ids],'winner')
        close(x.clearing_price,b.revenue.values[ids],'transaction')
        close(x.market_price,b.market_price.values[ids],'posted')
        close(x.bid,quotes[ids,dc],'actual ask')
        close(x.coefficient,COEF[x.choice.values],'action index')
        close(x.bid,x.coefficient*x.market_price,'scaled ask')
        win=x.winner.values==dc
        profit=np.where(win,(b.revenue-b.penalty).values[ids],0)
        close(x.realized,profit,'own profit')
        close(x.cumulative,np.cumsum(profit),'own cumulative')
        close(x.feedback_s,np.where(win,b.finish_s.fillna(end).values[ids],x.bid_s.values),'delayed reward')
        attr=x[names('A')].values
        if delta:
            alt=independent_alt(quotes[ids],dc,x,seed)
            close(x[names('alt')].values,alt,'counterfactual')
            payoff=delta*alt
        else:
            check('alt0' not in x,'unexpected extra information')
            payoff=np.zeros_like(attr)
        payoff[a,x.choice.values]=profit
        weight=x.N.values
        old=np.r_[C['initial_experience'],weight[:-1]]
        close(weight,old*C['rho']+1,'N')
        history=np.vstack([np.full(len(COEF),C['initial_attraction']),attr])
        close(attr,(C['phi']*old[:,None]*history[:-1]+payoff)/weight[:,None],'A')
        for bid in [False,True]:
            t=x.bid_s.values if bid else x.feedback_s.values
            intensity=np.where(t<cut,C['lambda_initial'],chosen)
            close(x.lambda_bid if bid else x.lambda_after,intensity,'lambda')
            scores=(history[seen] if bid else attr)*intensity[:,None]
            scores-=np.logaddexp.reduce(scores,axis=1)[:,None]
            prob=np.exp(scores)
            if bid:
                close(x.p_selected,prob[a,x.choice.values],'draw probability')
                close(x.p_max,prob.max(axis=1),'maximum probability')
                check((x.uniform.values>=0)&(x.uniform.values<1),'draw')
                cdf=prob.cumsum(axis=1)
                check((x.uniform.values<cdf[a,x.choice.values]+1e-12)&
                      (x.uniform.values>=cdf[a,x.choice.values]-prob[a,x.choice.values]-1e-12),'CDF')
            else:close(prob,x[names('P')].values,'softmax')
        ix=np.argsort(x.decision.values)
        seq=prob[ix]
        k=min(100,n//2)
        tail=seq[-k:]
        earlier=seq[-2*k:-k]
        tv=.5*np.abs(tail.mean(axis=0)-earlier.mean(axis=0)).sum()
        extra=seq[x.bid_s.values[ix]>=cut]
        check(k>0 and len(extra)>0,'insufficient data')
        summary.append(dict(dataset=name,seed=seed,method=m,dc=dc,role=role,delta=delta,
                    decisions=n,won=int(win.sum()),losses=int((~win).sum()),delayed=int((x.feedback_s>x.bid_s).sum()),
                    own_profit=x.cumulative.iloc[-1],mean_coef=x.coefficient.mean(),mean_peak=x.p_max.mean(),
                    first100_peak=seq[:k].max(axis=1).mean(),last100_peak=tail.max(axis=1).mean(),
                    last100_tv=tv,post_switch_saturation=(extra.max(axis=1)>=V['saturation']).mean(),
                    post_switch_peak=extra.max(axis=1).mean(),ever_saturated=(x.p_max>=V['saturation']).mean(),
                    max_N=weight.max(),initial_peak=seq[0].max(),tail_entropy=-(tail*np.log(np.maximum(tail,1e-300))).sum(axis=1).mean()/np.log(len(COEF))))
    return summary

def verify(args):
    name,seed,manifest,system,centers,chosen=args
    frames=[]
    for m in RUNS:
        frames.extend(verify_learning(name,seed,m,manifest.loc[m],chosen))
    result=audit_pair((name,seed,manifest,system,centers),output_root=ROOT,methods=RUNS)
    print('verified',name,seed,flush=True)
    return frames,result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=6)
    w=parser.parse_args().workers
    (ROOT/'audit.json').unlink(missing_ok=True)
    protocol=json.loads((ROOT/'protocol.json').read_text())
    check(protocol['config']==C and protocol['baseline']==SPEC,'config')
    for path in ['centers','system','manifest']:
        check(sha(B/(path+'.csv'))==protocol['baseline_'+path],'baseline changes')
    keys=['dataset','seed','method']
    frames=[]
    for file in ['manifest','system','centers']:
        idx=keys+(['dc'] if file=='centers' else [])
        df=pd.read_csv(ROOT/(file+'.csv'),dtype={'method':str},float_precision='round_trip').set_index(idx).sort_index()
        want=pd.MultiIndex.from_product([list(SPEC['datasets']),SPEC['seeds'],list(RUNS)]+([range(4)] if file=='centers' else []),names=idx)
        check(df.index.equals(want.sort_values()),'incomplete run matrix')
        frames.append(df)
    work=[(n,s,*(f.loc[(n,s)] for f in frames),protocol['frozen']['values'][n]) for n in SPEC['datasets'] for s in SPEC['seeds']]
    with ProcessPoolExecutor(min(w,len(work)),mp_context=mp.get_context('spawn')) as pool:
        out=list(pool.map(verify,work))
    diag=pd.DataFrame(row for block,_ in out for row in block)
    diag.to_csv(ROOT/'diagnostics.csv',index=False)
    report=dict(status='PASS',markets=len(frames[0]),centers=len(frames[2]),orders=int(frames[1].arrivals.sum()),
                auctions=int(frames[0].attempts.sum()),feedback=int(diag.decisions.sum()),delayed=int(diag.delayed.sum()),
                checks=['paired contracts and environment','Vickrey revenue','observed penalty once','capacity and integral','five metrics','feedback timing','N and attractions','softmax and draws','alternative settlements','cumulative returns'],by_dataset={})
    for name in SPEC['datasets']:
        counts=np.sum([row for _,(dataset,row) in out if dataset==name],axis=0)
        report['by_dataset'][name]=dict(zip(['orders','awarded','on_time','late','unfinished','unawarded'],map(int,counts)))
    dump(report,ROOT/'audit.json')
    print(report)
if __name__=='__main__':main()
