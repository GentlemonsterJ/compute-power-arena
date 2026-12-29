"""Derive historical cohort provenance without running a market or fitting any policy."""
import pandas as pd
from arena_v6.paper_adaptations import history as h
from arena_v6.half_market.market import partition

def main():
    rows, ids = [], []
    for (ds,split),p in h.PHASES.items():
        d=h._past(ds)
        hist,eligible=h._eligible(ds,split)
        orig=d[d.partition.eq(split+'_candidate')]
        for j in orig.itertuples():
            reason='prior_period' if j.t<3600*p.prior_h else 'not_reported_in_time' if j.reported>=3600*p.label_end_h else 'eligible'
            ids.append(dict(dataset=ds,split=split,job_id=j.Index,reason=reason))
        hw,_=h.hardware(ds,split)
        for seed in range(101,106):
            x,hours,off=h.inputs(ds,split,seed)
            pub=partition(x,seed,off)
            assert set(x.job_id)==set(eligible.index)
            assert len(pub)==len(x)//2
            rows.append(dict(dataset=ds,split=split,seed=seed,eligible_jobs=len(x),public_count=len(pub),
               prior_reports=len(hist),source_cutoff_h=p.prior_h,report_embargo_h=p.label_end_h,
               gpu_caps=' '.join(map(str,hw[2])),aemo_off=off,live_h=hours,drain_h=h.TAIL_H,
               ref_card_h=x.actual.sum(),actual_demand_pct=100*x.actual.sum()/hours/sum(hw[2]),
               max_hard_h=x.hard.max(),max_report_h=x.attrs['last_source_release_h']))
    pd.DataFrame(rows).to_csv(h.HERE/'history/episodes.csv',index=False)
    audit=pd.DataFrame(ids)
    audit.to_csv(h.HERE/'history/eligibility.csv',index=False)
    print(audit.groupby(['dataset','split','reason']).size())
    print(pd.DataFrame(rows).query('seed==101').to_string(index=False))

if __name__=='__main__':
    main()
