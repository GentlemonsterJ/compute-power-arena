"""Train only the V7 operating extension on pre-test episodes, with frozen price actors."""
from .experiment import HERE,play,write,digest,mp,ProcessPoolExecutor,as_completed,metrics,pd,np,argparse,monotonic,traceback
from .operations import Operations
from arena_v6.paper_adaptations.long_run import history_ext as h
from arena_v6.paper_adaptations import history
from arena_v6.paper_adaptations.mahrl import C
def fit(task):
    arm,ds,seed,episodes,root=task
    out=HERE/root/arm/ds/str(seed)
    out.mkdir(exist_ok=True,parents=True)
    if (out/'trained.json').exists():
        import json
        state=json.loads((out/'trained.json').read_text())
        assert state['episodes']==episodes
        assert all(digest(out/k)==v for k,v in state['hashes'].items())
        return 'verified',arm,ds,seed
    t=monotonic()
    try:
        ops=[Operations('rl',seed,train=True) for i in range(4)]
        rows=[]; best=-np.inf
        hw1=h.training_hw(ds)
        hw2=history.hardware(ds,'validation')
        val=history.inputs(ds,'validation',seed+999983)
        for ep in range(1,episodes+1):
            for phase in (('train','validation') if ep in {1,3,episodes} else ['train']):
                istrain=phase=='train'
                sample=seed+(ep-1)*C['training_seed_stride'] if istrain else seed+999983
                x,hours,off=h.inputs(ds,sample) if istrain else val
                hw,cpu=hw1 if istrain else hw2
                for o in ops:o.train=istrain
                y,audit,meters=play(ds,off,sample,[arm]*4,x,hours,hw,cpu,ops,True,seed)
                m,dc=metrics(y,dict(window=phase,seed=seed,layout='past',arm=arm),hours,audit,meters)
                for i,stat in enumerate(audit['controllers']):
                    log=ops[i].records
                    assert len(log)>0
                    error=abs(sum(r['reward'] for r in log)+log[0]['profit_before']-dc[i]['profit'])
                    assert error<1e-6
                    rows.append(dict(**dc[i],episode=ep,sample=sample,dataset=ds,steps=stat['steps'],
                        choices=stat['choices'],updates=stat['updates'],grad_norm=stat['grad_norm'],
                        reward_error=error,mean_profit=m['profit']))
                if not istrain and m['profit']>best:
                    best=m['profit']; selected=ep
                    for i,o in enumerate(ops):o.save(out/f'dc{i+1}.json')
                pd.DataFrame(rows).to_csv(out/'history.csv',index=False)
                print(arm,ds,seed,ep,phase,round(m['profit'],3),round(monotonic()-t,2),flush=True)
        write(out/'trained.json',dict(arm=arm,dataset=ds,seed=seed,episodes=episodes,selected=selected,
            validation=best,selection='highest mean operating profit on pre-test validation, earliest tie',
            hashes={f.name:digest(f) for f in [*out.glob('dc*.json'),out/'history.csv']},
            source={f:digest(HERE/f) for f in ('operations.py','pricing.py','experiment.py','business_train.py')},
            seconds=monotonic()-t))
        return arm,ds,seed,selected,best
    except Exception:
        (out/'failure.log').write_text(traceback.format_exc())
        raise
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+',default=['dron','nfsp','mahrl'])
    p.add_argument('--seeds',type=int,nargs='+',default=list(range(101,106)))
    p.add_argument('--workers',type=int,default=14)
    p.add_argument('--episodes',type=int,default=5)
    p.add_argument('--root',default='business_fit')
    args=p.parse_args()
    todo=[(a,d,s,args.episodes,args.root) for a in args.arms for s in args.seeds for d in ['alibaba','kestrel']]
    for d in ('kestrel','alibaba'):history._past(d)
    with ProcessPoolExecutor(max_workers=min(args.workers,len(todo)),mp_context=mp.get_context('fork')) as pool:
        for f in as_completed([pool.submit(fit,t) for t in todo]):print('done',f.result())
