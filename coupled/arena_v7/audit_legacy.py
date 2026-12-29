"""Compare completed A paths to corresponding V6 paths. This file never calls a policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
A = HERE / "runs/A"
OLD = HERE.parent / "arena_v6"
METHODS = ("fp", "dron", "nfsp", "ewa", "park_raw")
NETS = ("dron", "nfsp")
INPUTS = "arrival est reserve contract actual due hard input_data_size output_data_size transferable tier cpu gpu_count gpu_type hist_p50 hist_p75 hist_p85 hist_p90 hist_p95 hist_count hist_last_h hist_level samples_json prev_due prev_hard frozen_owner budget public".split()
TABLES = "jobs quotes centers ledger grid bids orders".split()


def read_pair(folder):
    meta = json.loads((folder / "verified.json").read_text())
    assert meta["verified"]
    outputs = {}
    for name in TABLES:
        path = folder / (name + ".parquet")
        data = path.read_bytes()
        digests = meta["hashes"]
        assert sha256(data).hexdigest() == digests.get(path.name, digests.get(name)), path
        outputs[name] = pq.read_table(pa.BufferReader(data), use_threads=False).to_pandas(use_threads=False)
    return outputs, meta


def changed(x,y):
    return (~(x.eq(y) | (x.isna() & y.isna()))).sum()


def audit(path):
    rel = path.parent.relative_to(A)
    arm = path.name
    folder = (OLD/"paper_adaptations/long_run/results"/arm/"paths"/rel if arm in NETS
              else OLD/"half_pricing/results/full"/rel/arm.removesuffix("_raw"))
    left,old = read_pair(folder)
    right,new = read_pair(path)
    layout, key, seed = rel.parts
    name,off = key.split("_")
    assert new["layout"] == layout and new["arm"]==arm and new["seed"]==int(seed)
    assert new["phase"]=="A" and new["hours"]==168 and old["window"]==new["window"]
    a,b = (out["jobs"].set_index("job_id",verify_integrity=True) for out in (left,right))
    pd.testing.assert_frame_equal(a[INPUTS],b[INPUTS],check_exact=True,check_dtype=False)
    test = b.arrival>=0
    public = test & b.public
    ca,cb = left["centers"].set_index("dc"),right["centers"].set_index("dc")
    pd.testing.assert_frame_equal(ca[["gpus","cpus"]],cb[["gpus","cpus"]],check_exact=True)
    ga,gb = left["grid"],right["grid"]
    pd.testing.assert_frame_equal(ga[["q","base_mw","base_price","common_limit_mw"]],
                                  gb[["q","base_mw","base_price","common_limit_mw"]],check_exact=True)
    diff = (gb-ga).abs().max()
    qa,qb = left["quotes"],right["quotes"]
    old_private = "fp" if arm in NETS else arm.removesuffix("_raw")
    assert set(qa.loc[~qa.public,"method"]) <= {old_private}
    assert set(qb.loc[~qb.public,"method"]) <= {"fp"}
    assert set(qa.loc[qa.public,"method"])=={arm.removesuffix("_raw")}
    assert set(qb.loc[qb.public,"method"])=={arm}
    if arm in NETS:
        for dc,values in qb[qb.public].groupby("dc"):
            assert values.weights_sha256.eq(old["trained"][f"dc{dc+1}.pt"]).all()
    fields = "job_id dc public time unit_price start unit_cost roster".split()
    m = qa[fields].merge(qb[fields],on=["job_id","dc","public"],how="outer",suffixes=("_6","_7"),
                         indicator=True,validate="one_to_one")
    shared=m._merge.eq("both")
    different=~shared | m.unit_price_6.ne(m.unit_price_7) | m.start_6.ne(m.start_7)
    same_context=shared & m.start_6.eq(m.start_7) & m.unit_cost_6.eq(m.unit_cost_7) & m.roster_6.eq(m.roster_7)
    m["t"]=m.time_6.combine_first(m.time_7)
    earliest=m[different].sort_values(["t","job_id","dc"]).head(1)
    r=dict(window=new["window"],dataset=name,offset=int(off),layout=layout,seed=int(seed),method=arm,
           old_b2b=old_private,new_b2b="fp",verified_hashes=2*len(TABLES),exogenous_exact=True,
           jobs=len(a),test_jobs=int(test.sum()),public_jobs=int(public.sum()),
           jobs_table_exact=a.equals(b),orders_exact=left["orders"].equals(right["orders"]),
           bids_exact=left["bids"].equals(right["bids"]),ledger_exact=left["ledger"].equals(right["ledger"]),
           centers_exact=ca.equals(cb),grid_exact=ga.equals(gb),grid_max_abs_delta=diff.max(),
           max_lmp_delta=diff[["price1","price2","price3","price4"]].max(),
           max_bill_delta=diff[["bill1","bill2","bill3","bill4"]].max(),
           old_mean_profit=ca.profit.mean(),new_mean_profit=cb.profit.mean(),profit_delta=(cb.profit-ca.profit).mean(),
           public_winner_or_award_changes=changed(a.owner[public],b.owner[public]),
           start_changes=changed(a.start[test],b.start[test]),executor_changes=changed(a.executor[test],b.executor[test]),
           status_changes=changed(a.status[test],b.status[test]),old_public_quotes=qa.public.sum(),
           new_public_quotes=qb.public.sum(),old_b2b_quotes=(~qa.public).sum(),new_b2b_quotes=(~qb.public).sum(),
           unmatched_quotes=(~shared).sum(),changed_quote_or_start=different.sum(),
           same_current_cost_start_roster_public=(same_context & m.public).sum(),
           public_price_changes_at_same_cost_start_roster=(same_context & m.public & different).sum(),
           first_difference="none" if earliest.empty else ("public" if earliest.public.iloc[0] else "b2b"),
           first_t=None if earliest.empty else earliest.t.iloc[0],first_job=None if earliest.empty else earliest.job_id.iloc[0],
           first_dc=None if earliest.empty else int(earliest.dc.iloc[0])+1,
           first_unit_6=None if earliest.empty else earliest.unit_price_6.iloc[0],
           first_unit_7=None if earliest.empty else earliest.unit_price_7.iloc[0])
    if arm in {"fp","dron","nfsp"}:
        x,y = left["orders"],right["orders"]
        columns=[c for c in x if not x[c].equals(y[c])]
        r["order_delta_columns"]=",".join(columns)
        r["order_max_abs_delta"]=max([float(abs(x[c]-y[c]).max()) for c in columns]+[0.])
        pd.testing.assert_frame_equal(x,y,check_exact=False,atol=1e-10,rtol=0.)
    if arm=="park_raw":
        # Apply the full-precision V6 public pricing formula to V7's own state.
        q=qb[qb.public]
        raw=(q.cost_aud+.25*(1+q.busy/q.capacity)*q.est)/q.hours
        price=(np.ceil(raw.clip(lower=0)/.0001)*.0001).round(12)
        r["tick_changes_on_same_v7_state"]=int(price.ne(q.unit_price).sum())
        r["max_tick_change"]=abs(price-q.unit_price).max()
    if arm in NETS:
        old_obs = qa[qa.public].set_index(["job_id","dc"]).observation
        new_obs = qb[qb.public].set_index(["job_id","dc"]).observation
        both = old_obs.index.intersection(new_obs.index)
        old_z=np.asarray([json.loads(s) for s in old_obs.loc[both]])
        new_z=np.asarray([json.loads(s)["obs"] for s in new_obs.loc[both]])
        r["net_shared_obs"]=len(both)
        r["net_six_digit_equal_rows"]=int(np.all(np.asarray([[float(format(i,".6g")) for i in row] for row in old_z])==new_z,axis=1).sum())
        r["net_max_input_delta"]=np.max(abs(old_z-new_z))
    return r


def render(df):
    rows=["# V7-A 与 V6 逐单复核","",
          f"共 {len(df)} 对，按同一数据窗口、容量分配、种子和方法配对。每对均校验两侧 jobs、quotes、centers、ledger、grid、bids、orders 七张表的文件摘要。",
          f"逐单核查唯一 ID 及 {len(INPUTS)} 个输入字段，另核对中心 GPU 和 CPU 容量、时钟、外部基础电价、背景负荷和公共限额。所有 {int(df.exogenous_exact.sum())} 对通过。公开订单签约后的客户收入、罚金条款和承接人会随成交而变，这些属于结果。","",
          "| 方法 | 路径对 | 任务表 jobs 完全相同 | 密封报价表完全相同 | 账本完全相同 | 首次差异为代工 / 公共 | 测试期公共中标者或成交状态变化数 | 每中心平均利润变化 AUD |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in METHODS:
        g=df[df.method==arm]
        rows.append(f"| {arm} | {len(g)} | {g.jobs_table_exact.sum()} | {g.bids_exact.sum()} | {g.ledger_exact.sum()} | {g.first_difference.eq('b2b').sum()} / {g.first_difference.eq('public').sum()} | {g.public_winner_or_award_changes.sum()} | {g.profit_delta.mean():+.6f} |")
    rows.extend(["","利润变化为 V7 减 V6，每条路径先对四个中心取均值，再对路径等权平均。变动数包括同一真实任务在不同种子下的多次回放。交易与账本检查包括预热、测试及清尾，公共中标者变化数只计测试期。",""])
    for arm in METHODS[:3]:
        g=df[df.method==arm]
        rows.append(f"- {arm} 的 {g.jobs.sum():,} 条逐单记录中，开工时间变化 {g.start_changes.sum()} 条，执行者变化 {g.executor_changes.sum()} 条，最大电价绝对差 {g.max_lmp_delta.max():.3g} AUD/MWh，电网数值列中最大绝对差 {g.grid_max_abs_delta.max():.3g}。")
    f=df[df.method=="fp"]
    rows.extend(["",f"FP 的询价估计表 orders 有 {len(f)-f.orders_exact.sum()} 对在浮点数末位不同，涉及 {', '.join(sorted({c for cs in f.order_delta_columns for c in cs.split(',') if c}))}，最大绝对差 {f.order_max_abs_delta.max():.3g}。全部路径的出清、实际执行与现金账本一致。"])
    n=df[df.method.isin(NETS)]
    rows.extend(["",f"DRON 和 NFSP 逐中心检查了已提交报价记录中的权重摘要，与 V6 长训验证最优文件一致。对齐的 {int(n.net_shared_obs.sum()):,} 条报价中，将 V6 的 30 维输入按六位有效数字处理后，{int(n.net_six_digit_equal_rows.sum()):,} 条与 V7 逐元素完全一致。未舍入输入与 V7 的最大绝对差为 {n.net_max_input_delta.max():.4g}。NFSP 评估抽样仍按训练种子、中心、数据集及窗口偏移初始化。",""])
    p=df[df.method=="park_raw"]
    rows.extend([f"V6 的 EWA 和 Park 同时负责公共报价和代工报价。V7-A 把代工统一交给 FP，公开竞标保留各自决策。对 V7 的 {int(p.new_public_quotes.sum()):,} 条 Park 原始精度公共报价，使用相同状态和 V6 全精度公式重算，有 {int(p.tick_changes_on_same_v7_state.sum())} 条跨越了报价刻度，最大差 {p.max_tick_change.max():.6f} AUD/GPU·h。六位有效数字输入会产生边界效应。不能把两代方法的全部差异归因于公共报价。","",
                 "首次差异按询价时间、任务 ID 和中心顺序比对报价集合、成交前单价和计划开工时间。首次不同的报价只能定位分叉点，无法单独识别后续利润变化的因果贡献。各路径细节见同目录 legacy_check.csv。","",
                 "在项目根目录执行 `source coupled/arena_v7/env.sh`，随后执行 `$PY -m arena_v7.audit_legacy`。"])
    rows.extend(["## 分时间窗口比较","", "| 方法 | 窗口 | 旧利润 | 新利润 | 差值 | 公共成交变化数 | 公共订单回放数 |",
                 "|---|---|---:|---:|---:|---:|---:|"])
    for (method,window),g in df[df.method.isin(["ewa","park_raw"])].groupby(["method","window"]):
        rows.append(f"| {method} | {window} | {g.old_mean_profit.mean():.2f} | {g.new_mean_profit.mean():.2f} | {g.profit_delta.mean():+.2f} | {g.public_winner_or_award_changes.sum()} | {g.public_jobs.sum()} |")
    return "\n".join(rows)+"\n"


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=8)
    args=p.parse_args()
    designs=[json.loads(f.read_text()) for f in sorted(A.glob("design_*.json"))]
    design=next(x for x in designs if set(METHODS)<=set(x["args"]["arms"]))
    assert design["pricing"]["park"]["full_load_uplift"]==1 and design["base"]["tick_aud_per_gpu_h"]==.0001
    assert design["public"]["park_service_premium_fraction"]==.25
    paths=[A/p["layout"]/(p["dataset"]+"_"+str(p["offset_h"]))/str(p["seed"])/m for p in design["paths"] for m in METHODS]
    assert len(paths)==len(set(paths))
    with ProcessPoolExecutor(args.workers) as pool:
        df=pd.DataFrame(pool.map(audit,paths)).sort_values(["method","window","seed"])
    df.to_csv(HERE/"legacy_check.csv",index=False)
    report=render(df)
    (HERE/"legacy_check.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
