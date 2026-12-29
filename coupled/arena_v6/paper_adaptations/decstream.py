"""MAS-DecStream responder, one-shot adaptation (Qwen3.5-2B + unchanged V6 FP).

Only a common-screened B2B candidate can propose. The final capacity/quota
checks still belong to the exchange. No shared model state contains raw logs.
"""
from bisect import bisect_right
from hashlib import sha256
import json
from math import exp, isfinite
import os
import socket

from arena_v6.half_pricing.terms import Site

VERSION = 'mas-responder-single-v1'


def context(v, request, start):
    """Local projections. No private owner terms or future schedule outcomes."""
    if request.owner < 0 or request.owner == v.dc:
        raise ValueError("a local CFP from another DC is required")
    if start < request.earliest or start + request.est + request.return_h > request.cutoff:
        raise ValueError('CFP candidate violates its service window')
    if not request.samples:
        raise ValueError("missing public reference sample")
    finish = start + request.est + request.return_h
    miss = sum(start+t+request.return_h > request.due for t in request.samples) / len(request.samples)
    active = [s for s in v.slots if s.start <= start < s.end]
    gpu = (sum(s.gpu for s in active)+request.gpu)/v.capacity
    cpu = (sum(s.cpu for s in active)+request.cpu)/v.cpu_capacity
    if max(gpu,cpu)>1:
        raise ValueError("insufficient capacity")
    return dict(gpu_count=int(request.gpu), est_h=float(request.est), proposed_start_h=float(start),
                free_now_frac=float(v.free_gpu/v.capacity),
                planned_peak_resource_at_start=float(max(gpu,cpu)),
                demand_ratio=float(v.recent_demand/(24*v.capacity)),
                late_fraction=miss, slack_h=float(request.due-finish))


def prompts(info):
    """One task-scoped CFP; prompts differ only in the action-label mapping."""
    def bucket(name, edges, levels):
        return levels[bisect_right(edges, info[name])]
    run = bucket('est_h',(1,6),('<1','1 to <6','6+'))
    now = bucket('free_now_frac',(0.01,.5),('<1%','1 to <50%','50%+'))
    load = bucket('planned_peak_resource_at_start',(.5,.85,1),('<50%','50 to <85%','85 to <100%','100%'))
    pressure = bucket('demand_ratio',(.5,.9),('<50%','50 to <90%','90%+'))
    risk = bucket('late_fraction',(.1,.3,.5),('<10%','10 to <30%','30 to <50%','50%+'))
    due = bucket('slack_h',(0,1),('late','on time by <1h','on time by 1h+'))
    task = (f'You are a GPU cluster responding to a subcontract request. '
            f'Propose if service is reliable, refuse if delay risk or local contention is serious. '
            f'Request: {info["gpu_count"]} GPU, {run} h. Hard checks passed. '
            f'Free GPU now {now}. Projected CPU/GPU bottleneck utilization at start including job {load}. '
            f'Prior 24h local demand/capacity {pressure}. Estimated delivery {due}. '
            f'Historical durations missing due at this start {risk}. ')
    return [task + word + ' Respond with just the letter.' for word in
            ('A) Propose B) Refuse.', 'A) Refuse B) Propose.')]


def interpret(scores):
    """Average signed A/B log odds for label-swap robustness; exact tie declines."""
    if len(scores)!=2:
        raise ValueError('missing reversed label')
    direct, swapped = scores
    if not all(isfinite(float(v[k])) for v in scores for k in ('zA','zB','pA','pair_mass')):
        raise ValueError('invalid model score')
    if any(not 0<=v['pA']<=1 or not 0<=v['pair_mass']<=1.0001 for v in scores):
        raise ValueError('invalid probability')
    odds = ((direct['zA']-direct['zB'])-(swapped['zA']-swapped['zB']))*.5
    p = 1/(1+exp(-odds)) if odds>=0 else exp(odds)/(1+exp(odds))
    return dict(propose=odds>0, p_propose=p, log_odds=odds, p_direct=direct['pA'],
                p_reverse=1-swapped['pA'], pair_mass=min(direct['pair_mass'],swapped['pair_mass']))


def infer(texts):
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as client:
        client.settimeout(180)
        client.connect(os.environ["DECSTREAM_SOCKET"])
        client.sendall(json.dumps(texts).encode()+b'\n')
        with client.makefile("rb") as reader:
            res=json.loads(reader.readline(16384))
    if 'error' in res:
        raise RuntimeError(res['error'])
    if res.get('model')!='Qwen3.5-2B':
        raise ValueError('unexpected responder model')
    return res['scores']


class DecStreamSite(Site):
    def __init__(self,dc,method,config,seed,params):
        if method!='fp' or not config.get('split'):
            raise ValueError('requires FP pricing and independent public channel')
        super().__init__(dc,method,config,seed,params)
        self.llm_log=[]

    def register(self,v,r):
        if self.dc!=v.dc or r.owner<0:
            raise ValueError('wrong observation or channel')
        if not super().register(v,r):
            return False
        start=self.candidate_start(r)
        info=context(v,r,start)
        texts=prompts(info)
        scores=infer(texts)
        vote=interpret(scores)
        self.llm_log.append(dict(dc=int(self.dc),job_id=r.id,owner=r.owner,time=float(v.now),
                                 version=VERSION,model="Qwen3.5-2B",**info,**vote,
                                 prompt_sha256=sha256(json.dumps(texts).encode()).hexdigest(),
                                 prompt_pair=json.dumps(texts),scores=json.dumps(scores)))
        if not vote['propose']:
            self.decline(r)
            return False
        return True


def audit_path(folder):
    """Offline-only audit of the chain: LLM response → platform screen → FP → award."""
    import pandas as pd
    llm=pd.read_parquet(folder/'llm.parquet')
    bids=pd.read_parquet(folder/'bids.parquet')
    quotes=pd.read_parquet(folder/'quotes.parquet')
    screen=pd.read_parquet(folder/'screen.parquet')
    if not quotes.method.eq('fp').all():
        raise ValueError('quote method changed')
    local_bids=bids[bids.owner>=0].set_index(['job_id','bidder'],verify_integrity=True)
    local_screen=screen[screen.job_id.isin(local_bids.index.get_level_values('job_id'))]
    checked=local_screen.set_index(['job_id','dc'],verify_integrity=True)
    submitted=quotes.loc[~quotes.public].set_index(['job_id','dc'],verify_integrity=True)
    issued=set()
    local_wins=0
    for row in llm.to_dict('records'):
        texts=prompts(row)
        if json.dumps(texts)!=row['prompt_pair'] or row['prompt_sha256']!=sha256(json.dumps(texts).encode()).hexdigest():
            raise ValueError('prompt mismatch')
        if row['model']!='Qwen3.5-2B' or row['version']!=VERSION:
            raise ValueError('model or prompt version mismatch')
        for k,x in interpret(json.loads(row['scores'])).items():
            if x!=row[k]:
                raise ValueError(f'mismatched response {k}')
        key=(row['job_id'],row['dc'])
        bid=local_bids.loc[key]
        if bid.owner!=row['owner'] or (key in checked.index)!=row['propose']:
            raise ValueError('local response did not reach the correct market')
        if row['propose']:
            issued.add(key)
            flags=checked.loc[key]
            if (key in submitted.index)==bool(flags.reserve_block or flags.quota_block):
                raise ValueError('quota screen and FP quote disagree')
        elif bid.status!='pass' or key in submitted.index or bid.won:
            raise ValueError('refused before bidding but present in market')
        local_wins+=int(bid.won)
    if (len(llm) and llm.duplicated(['job_id','dc']).any()) or issued!=set(checked.index) or not set(submitted.index)<=issued:
        raise ValueError('duplicate or missing registration')
    if local_wins!=int(local_bids.won.sum()):
        raise ValueError('unexplained subcontract winner')
    return dict(candidates=len(llm), proposed=len(issued), refused=len(llm)-len(issued),
                screened_out=len(issued)-len(submitted), submitted=len(submitted), wins=local_wins,
                disagree=int(((llm.p_direct>.5)!=(llm.p_reverse>.5)).sum()) if len(llm) else 0,
                min_pair_mass=llm.pair_mass.min() if len(llm) else None)


if __name__=='__main__':
    import argparse
    from pathlib import Path
    import pandas as pd
    parser=argparse.ArgumentParser()
    parser.add_argument('decstream_dir',type=Path)
    args=parser.parse_args()
    rows=[]
    for path in sorted((args.decstream_dir/'paths').glob('*/*/*/verified.json')):
        rec=json.loads(path.read_text())
        rows.append(dict(window=rec['window'],seed=rec['seed'],layout=rec['layout'],**audit_path(path.parent)))
    table=pd.DataFrame(rows)
    keys=['window','seed','layout']
    ref=pd.read_csv(args.decstream_dir/'market.csv')
    if not len(table) or not table[keys].sort_values(keys).reset_index(drop=True).equals(ref[keys].sort_values(keys).reset_index(drop=True)):
        raise ValueError('missing audited trajectories')
    table.to_csv(args.decstream_dir/'responder_audit.csv',index=False)
    print(table.groupby('window')[['candidates','proposed','refused','screened_out','submitted','wins','disagree']].sum().to_string())
