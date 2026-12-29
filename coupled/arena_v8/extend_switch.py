"""Use the same price intervention and operating permissions on both Alibaba weeks."""
import argparse,os,itertools
from time import monotonic
from . import run as r

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=8)
    args=ap.parse_args()
    inputs=[p for p,arm,i,opp in r.jobs('main') if arm=='joint' and p['dataset']=='alibaba']
    tasks=[((p,arm,i,op),'switch','switch',168) for p,arm,i,op in itertools.product(inputs,
           ('joint','network','adaptive','prior'),range(4),('low','up','high','down'))]
    assert len(tasks)==640
    d=r.ROOT/'runs/switch'
    d.mkdir(parents=True,exist_ok=True)
    r.e.write(d/f'plan_extra_{os.getpid()}.json',dict(source=r.fingerprint(),config=r.CONFIG,tasks=tasks))
    print(len(tasks))
    t0=monotonic()
    with r.e.ProcessPoolExecutor(max_workers=args.workers,mp_context=r.e.mp.get_context('fork')) as pool:
        for i,f in enumerate(r.e.as_completed([pool.submit(r.run_one,t) for t in tasks])):
            print(i+1,round(monotonic()-t0),f.result(),flush=True)
