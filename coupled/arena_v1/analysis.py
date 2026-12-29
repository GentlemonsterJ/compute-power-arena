"""Read-only post-run evaluation. The live environment never imports this module."""
import json,gzip
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from scipy.stats import t
import pandas as pd
import numpy as np
from run import OUT,CFG,RULES,tasks,folder,write_json
from environment import allocation_rng
from market import Bid,eligible_costs,choose
from planning import EPS

KEY=["dataset","hours","seed"]
METHODS=["adaptive","history","fixed_belief","no_cf","no_opponent","cost","markup","ewa",
         "no_trade","no_grid_feedback","opf","flat"]


def rows(p):
    with gzip.open(p/"rounds.jsonl.gz","rt") as stream:
        for l in stream:yield json.loads(l)


def decisions(log):
    """Mark only observable winner labels as observable. Losing envelopes are offline truth."""
    r=log["request"]; ref=(r["earliest"]+r["due"]-r["est"])/2
    public=log["public"]
    truth={b["bidder"]:b for b in log["bids"]}
    out=[]
    for key,m in log["decisions"].items():
        if not m.get("joint"):continue
        dc=int(key)
        changed=abs(m["posterior"][0]-m["weights"][0])>1.e-9
        item=dict(id=log["id"],dc=dc,time=log["time"],participants=len(log["participants"]),
                  p_sale=m["p_sale"],sale=public["sold"],brier=(m["p_sale"]-int(public["sold"]))**2,
                  prior_fast=m["weights"][0],post_fast=m["posterior"][0],weight_changed=changed,
                  unsupported=m["predictive_mass"]<1e-15,
                  action_shift=m.get("prior_index",0)!=m.get("index",0),
                  price=truth.get(dc,{}).get("price"),winner=public["winner"],public_price=public["price"],
                  chosen_gain=m.get("chosen_gain"))
        sample=[]
        for rival,bid in truth.items():
            if dc==rival:continue
            pts=[(z["prob"],price,float(s<=ref)) for z in m["joint"] for k,price,s in z["bids"] if k==rival]
            if not pts:continue
            w,p,t=np.array(pts).T
            if w.sum()<=0:continue
            price=np.average(p,weights=w)
            early=np.average(t,weights=w)>=.5
            sample.append((abs(price-bid["price"]),float(early==(bid["start"]<=ref)),rival==public["winner"]))
        item["observed_mae"]=next((p for p,t,w in sample if w),None)
        item["observed_start"]=next((t for p,t,w in sample if w),None)
        item["all_errors"]=[s[0] for s in sample]
        item["all_start"]=[s[1] for s in sample]
        out.append(item)
    return out


def reprice(log,seed):
    """Ex post diagnostic, varies one price with all envelopes, local reserve and start frozen."""
    asks=[Bid(**d) for d in log["bids"]]
    extra=lambda b:(log["request"]["input_gb"]+log["request"]["output_gb"])*RULES["transfer_aud_GB"][b.bidder]
    results=[]
    for b in asks:
        ids=set()
        for p in RULES["offer_prices"]:
            other=[x for x in asks if x.bidder!=b.bidder]
            pool=other+[Bid(b.bidder,p,b.start,b.finish,b.gpu,b.hours)]
            w=choose(eligible_costs(pool,log["fallback"],extra),allocation_rng(seed,log["id"]))
            ids.add(w.bidder if w else log["owner"])
        results.append(len(ids)>1)
    return any(results)


def shifts(case):
    d,w,seed,method=case
    p=folder(case)
    meta=json.loads((p/"meta.json").read_text())
    s=meta["run"]
    ids=dict(dataset=d,hours=w,seed=seed,case=method)
    centers=pd.read_csv(p/"centers.csv")
    orders=pd.read_parquet(p/"jobs.parquet")
    assert orders.job_id.is_unique and len(orders)==s["jobs"]
    assert np.allclose(orders.inquiry,orders.asked*RULES["auction_cost"])
    assert np.allclose(orders.service,orders.locked_price*orders.committed_hours*orders.success)
    assert np.allclose(orders.transfer,
        [(q.input_data_size+q.output_data_size)*RULES["transfer_aud_GB"][q.executor] if q.outsourced else 0
         for q in orders.itertuples()])
    assert (orders.termination_penalty+EPS>=orders.delay_penalty_rate*(orders.hard-orders.due)).all()
    expected=np.where(orders.success,np.maximum(0.,orders.delivered-orders.due)*orders.delay_penalty_rate,
                      orders.termination_penalty)
    assert np.allclose(orders.fine,expected) and np.allclose(orders.fine[orders.on_time],0)
    assert (orders.owner.ne(orders.executor)==orders.outsourced).all()
    assert np.isclose(orders.customer.sum(),s["customer"])
    assert (orders.loc[orders.outsourced,"first_plan"]==orders.loc[orders.outsourced,"last_plan"]).all()
    assert (orders.loc[orders.start.notna(),"start"]>=orders.loc[orders.start.notna(),"ready"]).all()
    h=pd.read_csv(p/"earnings.csv")
    assert len(h)==4*(w+CFG["tail"]) and not h.duplicated(["hour","dc"]).any()
    assert np.allclose(h.groupby("dc").last().profit,centers.profit)
    s.update(immediate_impossible=int((orders.arrival+orders.actual>orders.due).sum()),
             immediate_hard=int((orders.arrival+orders.actual>orders.hard).sum()),
             terminated=int((~orders.success).sum()),unstarted=int(orders.start.isna().sum()),
             failed_remote=int((~orders.success&orders.outsourced).sum()))
    with np.load(p/"grid.npz") as x:
        s["feedback_max"]=np.max(abs(x["lmp"]-x["lmp0"]))
        assert np.isclose(s["energy"], x["mw"].sum())
        assert np.allclose(x["gen"].sum(axis=1),x["load"].sum(axis=1))
        assert np.isclose(x["busy"].sum(),orders.worked_h.sum()) and np.isclose(s["electricity"],(x["mw"]*x["price"]).sum())
    allrows=list(rows(p))
    assert [r["id"] for r in allrows]==orders.job_id.tolist()
    auctions=[r for r in allrows if "participants" in r]
    assert len(auctions)==s["asked"]
    assert all(r["reservation"] is not None for r in auctions)
    assert sum(len(r["bids"]) for r in auctions)==s["bids"]
    counts=Counter(r["owner_action"] for r in allrows)
    s.update(run_now=counts["RunNow"],run_later=counts["RunLater"],
             no_slot=sum(x["reservation"] is None for x in allrows),
             empty=sum(not r["participants"] for r in auctions),
             withdrew=sum(bool(r["participants"]) and not r["bids"] for r in auctions),
             rejected=sum(bool(r["bids"]) and not r["public"]["sold"] for r in auctions),
             multi=sum(len(r["bids"])>=2 for r in auctions),
             registration_pass=3*len(auctions)-s["registered"],
             price_changes_executor=sum(reprice(r,seed) for r in auctions if r["bids"]),
             competition_price_switch=sum(reprice(r,seed) for r in auctions if len(r["bids"])>1))
    assert s["wins"]+s["empty"]+s["withdrew"]+s["rejected"]==s["asked"]
    dec=[item for r in auctions for item in decisions(r)]
    def avg(a):return float(np.mean(a)) if a else np.nan
    s.update(decisions=len(dec),weight_updates=sum(z['weight_changed'] for z in dec),
             outside_support=sum(z['unsupported'] for z in dec),
             prior_action_changes=sum(z['action_shift'] for z in dec),
             observable_brier=avg([z["brier"] for z in dec]),
             public_price_mae=avg([z["observed_mae"] for z in dec if z["observed_mae"] is not None]),
             visible_n=sum(z["observed_mae"] is not None for z in dec),
             public_start_accuracy=avg([z["observed_start"] for z in dec if z["observed_start"] is not None]),
             offline_price_mae=avg([q for z in dec for q in z["all_errors"]]),
             offline_start_accuracy=avg([q for z in dec for q in z["all_start"]]),
             offline_n=sum(len(z["all_errors"]) for z in dec))
    speed=[]
    for k in range(4):
        seq=[x for x in dec if x['dc']==k]
        speed.append(next((ii+1 for ii,z in enumerate(seq) if z['action_shift']),np.nan))
    centers["eligible_to_first_change"]=speed
    replans=pd.read_csv(p/'replans.csv',dtype={"event":str})
    s['auction_moves']=int(replans.reason.eq("auction").sum())
    involved={r["id"]:(r["owner"],r["executor"]) for r in auctions}
    s["other_moves"]=sum(k not in involved[e] for k,e in zip(replans.dc,replans.event) if e in involved)
    return s,centers.assign(**ids),[dict(**ids,**{k:v for k,v in z.items() if not k.startswith("all_")}) for z in dec]


def compare(d,w,seed,method):
    a=folder((d,w,seed,"adaptive")); b=folder((d,w,seed,method))
    x=pd.read_parquet(a/"jobs.parquet");y=pd.read_parquet(b/"jobs.parquet")
    assert x.job_id.equals(y.job_id)
    for col in ["owner","arrival","customer","gpu","est","actual","due","hard","input_data_size","output_data_size","transferable"]:
        assert x[col].equals(y[col])
    with np.load(a/"grid.npz") as u,np.load(b/"grid.npz") as v:
        assert np.array_equal(u["rrp"],v["rrp"]) and np.array_equal(u["demand"],v["demand"])
        load=abs(u["mw"]-v["mw"])
        gap=abs(u["price"]-v["price"])
    def offers(p):
        return {(r["id"],o["bidder"]):o for r in rows(p) for o in r.get("bids",[])}
    m=offers(a); n=offers(b); common=m.keys()&n.keys()
    return dict(dataset=d,hours=w,seed=seed,vs=method,
        diff_site=int((x.executor!=y.executor).sum()),
        diff_start=int(((x.start.fillna(-1)-y.start.fillna(-1)).abs()>EPS).sum()),
        diff_hours=int((load.max(axis=1)>1e-10).sum()),max_mw_change=float(load.max()),
        max_price_change=float(gap.max()),diff_outsource=int(x.asked.ne(y.asked).sum()),
        common_bids=len(common),bid_price_changes=sum(abs(m[k]['price']-n[k]['price'])>EPS for k in common),
        bid_time_changes=sum(abs(m[k]['start']-n[k]['start'])>EPS for k in common))


def summary_stats(s):
    out=[]
    for (d,h),g in s.groupby(["dataset","hours"]):
        a=g[g.case=="adaptive"].set_index("seed")
        for method,f in g.groupby('case'):
            b=f.set_index("seed")
            for field in ['profit','coverage','on_time_pct','electricity','wins','utilization','cost','peak','price_feedback_mae']:
                change=(a[field]-b[field]).dropna()
                if len(change)<2:continue
                half=t.ppf(.975,len(change)-1)*change.sem()
                out.append(dict(dataset=d,hours=h,case=method,metric=field,adaptive_minus_other=change.mean(),
                                sd=change.std(),low=change.mean()-half,high=change.mean()+half,n=len(change)))
    return pd.DataFrame(out)


def main():
    with ProcessPoolExecutor(max_workers=10) as pool:
        triples=list(pool.map(shifts,tasks()))
        diffs=list(pool.map(compare_task,[k for k in tasks() if k[-1] in METHODS and k[-1]!="adaptive"]))
    s=pd.DataFrame([z[0] for z in triples])
    assert s.groupby(KEY).order_hash.nunique().max()==1
    c=pd.concat([z[1] for z in triples],ignore_index=True)
    predictions=pd.DataFrame([item for _,_,dec in triples for item in dec])
    pd.DataFrame(diffs).to_csv(OUT/'matched_plans.csv',index=False)
    s.to_csv(OUT/'runs.csv',index=False)
    c.to_csv(OUT/'centers.csv',index=False)
    predictions.to_csv(OUT/'predictions.csv',index=False)
    summary_stats(s).to_csv(OUT/'paired.csv',index=False)
    fields=[k for k in s.select_dtypes("number") if k not in KEY]
    agg=s.groupby(['dataset','hours','case'])[fields].agg(['mean','std'])
    agg.columns=[k+'_'+v for k,v in agg.columns]
    agg.reset_index().to_csv(OUT/'comparison.csv',index=False)
    z=c[c.case.str.startswith("rotate")].copy()
    z=z[z.dc+1==z.case.str[-1].astype(int)].copy()
    z=z.merge(c[c.case=='markup'][[*KEY,'dc','profit']],on=KEY+['dc'],suffixes=('','_all_markup'))
    z["improvement"]=z.profit-z.profit_all_markup
    z.to_csv(OUT/'rotation.csv',index=False)
    print(len(s),"runs",len(c),"center records",int(s.jobs.sum()),"order records incl repeated seeds")
    print(s.query('case=="adaptive"').groupby(['dataset','hours'])[
        ['run_now','run_later','asked','empty','registered','multi','wins','weight_updates','prior_action_changes','profit','coverage']
        ].mean().round(3).to_string())


def compare_task(k):
    return compare(*k)

if __name__=="__main__":main()
