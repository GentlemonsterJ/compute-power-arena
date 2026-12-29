"""Offline, single intervention check. Run after run.py from coupled.

Only the audit harness selects an observed contract. The alternate actor receives
one instruction, withdraw at the designated request, and no offline outcomes.
"""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
import hashlib
import json
import math
import sys

import numpy as np
import pandas as pd

from agents import Agent
from beliefs import predict_outcome
from environment import Arena
from run import CFG, HERE, RULES, folder, serializable, write_json
from stream import load

OUT=HERE/"outputs"/"cf"
SEED=101


class WithdrawOnce(Agent):
    def bid(self,v,r,names,opts):
        original,report=super().bid(v,r,names,opts)
        if r.id!=self.withdraw_id:
            return original,report
        assert original is not None
        worlds=self.predictor.scenarios(v,r,names,self.c)
        self.events[r.id]=(predict_outcome(worlds,self.weights,None,self.c,r),r)
        report["would_choose"]=report["index"]
        report["index"]=0
        report["chosen_gain"]=0.
        report["p_sale"]=sum(self.weights[m]*p for m,p,b in self.events[r.id][0] if b is not None)
        return None,report


def save(a,p):
    _,centers,jobs,h=a.run()
    p.mkdir(exist_ok=True,parents=True)
    centers.to_csv(p/"centers.csv",index=False)
    jobs.to_parquet(p/"jobs.parquet",index=False)
    np.savez_compressed(p/"grid.npz",**h)
    pd.DataFrame(a.hour_log).to_csv(p/"earnings.csv",index=False)
    with gzip.open(p/"rounds.jsonl.gz","wt") as out:
        for row in a.rounds:
            print(json.dumps(serializable(row),allow_nan=False),file=out)
    return json.loads(json.dumps(serializable(a.rounds),allow_nan=False))


def read(path):
    with gzip.open(path/"rounds.jsonl.gz","rt") as f:
        return [json.loads(line) for line in f]


def paired(ds):
    p=OUT/ds
    p.mkdir(exist_ok=True,parents=True)
    hours=CFG["hours"]*(2 if ds=="alibaba" else 1)
    s=load(ds,SEED,hours,CFG["offset"],CFG["tail"])
    factual=folder((ds,hours,SEED,"adaptive"))
    fingerprint=hashlib.sha256(repr(s.jobs).encode()).hexdigest()
    if (factual/"order_trace.json").exists():
        meta=json.loads((factual/"meta.json").read_text())
        assert meta["run"]["order_hash"]==fingerprint
        assert meta["run"]["pricing"]=="hybrid"
        rows=read(factual)
    else:
        factual=p/"normal"
        rows=save(Arena(s,"adaptive","hybrid"),factual)
    target=next(i for i,row in enumerate(rows) if row.get("public",{}).get("sold",False))
    row=rows[target]
    actor=row["public"]["winner"]
    key=row["id"]
    print(ds,len(rows),"first sale",target,key,actor+1,flush=True)
    agents=[(WithdrawOnce if k==actor else Agent)(k,"adaptive","hybrid",deepcopy(RULES),SEED)
            for k in range(4)]
    agents[actor].withdraw_id=key
    branch=load(ds,SEED,hours,CFG["offset"],CFG["tail"])
    assert s.jobs==branch.jobs and s.actual==branch.actual
    for field in ("demand","rrp","idle","beta","cap"):
        assert np.array_equal(getattr(s,field),getattr(branch,field))
    alt=save(Arena(branch,agents=agents),p/"withdraw")
    assert [r["id"] for r in rows]==[r["id"] for r in alt]
    assert rows[:target]==alt[:target]
    assert row["participants"]==alt[target]["participants"]
    assert [b for b in row["bids"] if b["bidder"]!=actor]==alt[target]["bids"]
    for k in ("owner","time","fallback","reservation","ask_expected","owner_action","request"):
        assert row[k]==alt[target][k]
    before=row["decisions"][str(actor)]
    after=alt[target]["decisions"][str(actor)]
    assert before["index"]==after["would_choose"]
    assert before["candidates"]==after["candidates"]
    assert before["joint"]==after["joint"]
    assert alt[target]["executor"]!=actor
    write_json(p/"intervention.json",dict(dataset=ds,seed=SEED,actor=actor,target=target,id=key,
                hours=hours,tail=CFG["tail"],order_hash=fingerprint,
                factual=str(factual.relative_to(HERE)),normal_round=row,alternate_round=alt[target]))
    print(ds,"branch verified",flush=True)


if __name__=="__main__" and "--simulate" in sys.argv:
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(paired,CFG["datasets"]))


def analyze(ds):
    prefix=OUT/ds
    f=json.loads((prefix/"intervention.json").read_text())
    idx,k,j=f["target"],f["actor"],f["id"]
    normal=HERE/f["factual"]
    archive=folder((ds,f["hours"],SEED,"adaptive"))
    if (archive/"order_trace.json").exists() and normal!=archive:
        assert read(archive)==read(normal)
        normal=archive
    paths=[normal,prefix/"withdraw"]
    left,right=map(read,paths)
    assert left[:idx]==right[:idx]
    assert left[idx]==f["normal_round"] and right[idx]==f["alternate_round"]
    assert left[idx]["participants"]==right[idx]["participants"]
    assert [b for b in left[idx]["bids"] if b["bidder"]!=k]==right[idx]["bids"]
    q=f["normal_round"]
    report=q["decisions"][str(k)]
    r=report["candidates"][report["index"]]
    first=math.floor(q["time"])
    end=first+max(25,math.ceil(q["request"]["due"])-first+1)
    h0,h1=[pd.read_csv(p/"earnings.csv").set_index(["hour","dc"]) for p in paths]
    assert h0.loc[:first-1].equals(h1.loc[:first-1])
    for p,ledger in zip(paths,(h0,h1)):
        np.testing.assert_allclose((ledger.sold-ledger.bought).groupby(level=0).sum(),0.,atol=1e-8)
        assert np.allclose(pd.read_csv(p/"centers.csv").profit,ledger.loc[ledger.index.levels[0][-1]].profit)
    delta=h0-h1
    delta.to_csv(prefix/"delta_hourly.csv")
    base,alt=[pd.read_parquet(p/"jobs.parquet").set_index("job_id") for p in paths]
    exog=["owner","arrival","est","actual","hard","due","customer","input_data_size","output_data_size"]
    assert base[exog].equals(alt[exog])
    with np.load(normal/"grid.npz") as a,np.load(paths[1]/"grid.npz") as b:
        for tag in ("rrp","demand"):
            np.testing.assert_array_equal(a[tag],b[tag])
        for tag in ("price","busy","mw"):
            np.testing.assert_array_equal(a[tag][:first],b[tag][:first])
    assert base.loc[j,"executor"]==k and alt.loc[j,"executor"]!=k
    later=base.index[idx+1:]
    changes=(base.loc[later,"executor"]!=alt.loc[later,"executor"]).sum()
    starts=(base.loc[later,"start"].fillna(-1)-alt.loc[later,"start"].fillna(-1)).abs().gt(1e-9).sum()
    key=min(end-1,max(delta.index.levels[0]))
    finish=max(delta.index.levels[0])
    def receipts(table):
        return table.service.where(table.executor==k,0.)
    impact=pd.DataFrame(dict(owner=base.owner,normal_executor=base.executor,pass_executor=alt.executor,
        normal_start=base.start,pass_start=alt.start,normal_service=receipts(base),pass_service=receipts(alt),
        customer_fine_delta=(base.fine-alt.fine).where(base.owner==k,0.),
        purchased_delta=(base.service-alt.service).where(base.owner==k,0.),
        transfer_delta=(base.transfer-alt.transfer).where(base.owner==k,0.),
        inquiry_delta=(base.inquiry-alt.inquiry).where(base.owner==k,0.)))
    impact.to_csv(prefix/"impact.csv")
    profit_delta=delta.loc[(finish,k)]
    assert np.isclose((impact.normal_service-impact.pass_service).sum(),profit_delta.sold)
    assert np.isclose(impact.customer_fine_delta.sum(),profit_delta.fines)
    assert np.isclose(profit_delta.customer+profit_delta.sold-profit_delta.bought-profit_delta.electricity-
                      profit_delta.transfer-profit_delta.fines-profit_delta.auction,profit_delta.profit)
    next_effect=impact.iloc[idx+1:].loc[lambda x:x.normal_service!=x.pass_service]
    gain=delta.loc[(finish,k),"profit"]
    horizon=delta.loc[(key,k),"profit"]
    pred=report["chosen_gain"]
    return dict(dataset=ds,seed=SEED,job_id=j,order_position=idx+1,time_h=q["time"],owner=int(q["owner"])+1,
                seller=k+1,alternate_executor=int(alt.loc[j,"executor"])+1,forecast_h=base.loc[j,"est"],
                actual_h=base.loc[j,"actual"],win_probability=r["p_win"],
                contracted_price=r["price"],paid=base.loc[j,"service"],predicted_gain=pred,
                horizon_end_h=key+1,matched_window_delta=horizon,matched_absolute_gap=abs(horizon-pred),
                full_end_h=finish+1,profit_with=h0.loc[(finish,k),"profit"],
                profit_pass=h1.loc[(finish,k),"profit"],full_delta=gain,
                full_absolute_gap=abs(gain-pred),later_executor_changes=int(changes),later_start_changes=int(starts),
                first_changed_service=str(next_effect.index[0]) if len(next_effect) else "无",
                next_normal=next_effect.normal_service.iloc[0] if len(next_effect) else 0.,
                next_pass=next_effect.pass_service.iloc[0] if len(next_effect) else 0.,
                later_receipt_delta=profit_delta.sold-base.loc[j,"service"],power_delta=profit_delta.electricity,
                penalty_delta=profit_delta.fines,other_expense_delta=profit_delta.bought+profit_delta.transfer+
                profit_delta.auction)


def document(rows):
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"paired.csv",index=False)
    print(df.to_string(index=False))
    lines=["# 首笔成交的离线撤回实验","",
        "每套数据选种子 101、四中心 adaptive、混合节点电价下按到达顺序的第一笔实际成交。"
        "将该单的实际中标者在报名后改为放弃一次，重新清算并执行到窗口结束，其他中心继续独立响应。"
        "这个选择只在离线评估中使用，卖方不接收实际落标价或未来事件。", "",
        "两条轨迹的初始状态、订单、真实时长、电网外生序列和随机种子相同。"
        "程序核对干预前全部轮次、完整已结算小时的电费与负荷，目标轮的报名、其他密封报价、"
        "所有者本地回退和目标方的候选预测。放弃分支按照 Pass 重新生成可观测事件似然。", "",
        "|轨迹|订单序号 / ID|原签约方|中标方|撤回后执行方|预计中标概率|预测增量|同期实际差|同期绝对差|全窗实际差|",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append("|{dataset}|{order_position} / {job_id}|DC{owner}|DC{seller}|DC{alternate_executor}|"
                     "{win_probability:.2%}|{predicted_gain:.4f}|{matched_window_delta:.4f}|"
                     "{matched_absolute_gap:.4f}|{full_delta:.4f}|".format(**r))
    lines+=["","所有利润单位为 AUD，差值取原中标方在实际出价分支的利润减去其在放弃分支的利润。"
        "预测值为获知胜负之前，相对 Pass 的加权预期增量，含交付风险、机会成本和预测电费。"
        "同期实际差取推演覆盖的最后一个完整电力时段末的累计经营利润差。"
        "完整窗口还包括 48 小时清尾。后续真实到达、调度、反馈和违约均可能扩大或抵消首单差异。",""]
    for r in rows:
        lines.append("- {dataset} 的订单在第 {time_h:.3f} 小时到达，预计 {forecast_h:.3f} 小时，"
                     "实际 {actual_h:.3f} 小时，单价 {contracted_price:.3f} AUD/GPU·h，实际付款 {paid:.4f} AUD。"
                     "推演截至第 {horizon_end_h} 小时，完整窗口截至第 {full_end_h} 小时。"
                     "两分支中后续有 {later_executor_changes} 单执行方变化、{later_start_changes} 单开工时间变化，"
                     "包括是否启动的差异。".format(**r))
    lines+=["","## 为什么全窗差额偏离首单预计收益","",
            "下表使用原中标方的完整账本。初始客户收入相同。各差额仍按事实分支减撤回分支计算。支出增量为负表示省钱。"
            "其他支出包括委托付款、传输和询价费。每笔订单的分解见各目录 impact.csv。","",
            "|轨迹|首笔执行费|后续执行收入差|电费差|罚金差|其他支出差|利润差|",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append("|{dataset}|{paid:.4f}|{later_receipt_delta:.4f}|{power_delta:.4f}|"
                     "{penalty_delta:.4f}|{other_expense_delta:.4f}|{full_delta:.4f}|".format(**r))
    lines.append("")
    for r in rows:
        lines.append("- {dataset} 首笔之后第一笔改变该中心执行收入的订单是 {first_changed_service}，"
                     "事实分支收入 {next_normal:.4f} AUD，撤回分支收入 {next_pass:.4f} AUD。".format(**r))
    lines+=["","每个样本都以已经中标为筛选条件，只有一次实现，并且线上预测没有展开所有后续到达和策略反应。"
        "表中偏差用于检查预期与实际的差异，无法推断总体估计无偏性、方法优劣或统计显著性。", "",
        "从 coupled 目录用与主实验相同的环境运行 `python arena_v1/cf_audit.py --simulate`。"
        "已有分支时省略 --simulate 即可核验和重建本表。原始输出位于 [outputs/cf](outputs/cf/)，"
        "其中每套轨迹的 intervention.json 给出两分支当轮记录，delta_hourly.csv 给出逐中心逐时累积账本差。"
        "JSON 和 CSV 中原始中心编号由 0 开始，paired.csv 和本文从 DC1 开始。"]
    (HERE/"CF.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    document([analyze(ds) for ds in CFG["datasets"]])
