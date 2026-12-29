"""Additional read-only tests of local availability and constrained buyer choices."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from arena_v4.inputs import hardware, cpu_capacity
from arena_v4.run import digest
from .engine import Engine
from .history import prepare
from .market import keyed_rng
from .policies import Rule
from .risk import buyer_cost
from .run import frame_for
from .stages import ROOT

ARMS = ('proof', 'risk', 'choice', 'soft')
EPS = 1e-6


def conflict_intervals(spans, view, task):
    # Close and open events at the same time are summed. No Calendar API.
    changes = defaultdict(lambda: [0, 0])
    for s in spans:
        for sign, t in ((1,s.start),(-1,s.end)):
            pair = changes[t]
            pair[0] += sign*s.gpu
            pair[1] += sign*s.cpu
    gpu, cpu, last = task.gpu, task.cpu, -np.inf
    for t in sorted(changes):
        if gpu > view.capacity or cpu > view.cpu_capacity:
            yield last, t
        gpu += changes[t][0]
        cpu += changes[t][1]
        last = t
    if gpu > view.capacity or cpu > view.cpu_capacity:
        yield last, np.inf


def first_start(v, j):
    if v.model != j.model:
        return None
    t = v.now
    # To fit until the hard deadline, the start has to be after every
    # overlapping conflict in the guard, including conflicts in future hours.
    if v.firm_guard and any(w.booking=='firm' and w.start is None for w in v.work):
        for a,b in conflict_intervals(v.firm_guard,v,j):
            if a < j.hard:
                t = max(t,b)
    # The regular hold is shorter. Jump to the end of each obstructing interval.
    for a,b in conflict_intervals(v.slots,v,j):
        if a < min(j.hard,t+j.reserve) and b > t:
            t = b
    return t if t+j.est<=j.due else None


class Observer(Rule):
    """Passively copy values from the same public observation as the real rule."""
    def dispatch(self,v,j):
        self.checks[j.id] = first_start(v,j)
        return super().dispatch(v,j)

    def accept(self,v,j,d,offers,best):
        result = super().accept(v,j,d,offers,best)
        if self.c['risk_mode']=='risk' and len(offers)>=2:
            self.seen[j.id] = (j,d,offers,best,result)
        return result


def choices(info,seen,cfg,seed):
    # Counterfactual values are evaluated after the full run. No output from
    # this function goes to the deciding agents, including their next order.
    out = []
    for jid,(j,d,offers,best,accepted) in seen.items():
        rnd = cfg['tie_decimals_aud']
        scores = [round(x.cost,rnd) for x in offers]
        ties = [x for x,k in zip(offers,scores) if k==min(scores)]
        top = ties[int(keyed_rng(seed,jid).integers(len(ties)))] if len(ties)>1 else ties[0]
        assert top==best
        risk = [buyer_cost(j,x.finish,x.payment,x.transfer,cfg)[0] for x in offers]
        index = offers.index(top)
        alternative = int(np.argmin(risk))
        low = offers[alternative]
        assert accepted == (round(risk[index],rnd)<round(d.fallback,rnd))
        chosen = risk[index] if accepted else d.fallback
        gain = max(0.,chosen-risk[alternative])
        out.append(dict(**info,job_id=jid,owner=j.owner+1,n_offers=len(offers),
                        local_aud=d.fallback,top_seller=top.seller+1,
                        top_market_aud=top.cost,top_buyer_aud=risk[index],accepted=accepted,
                        chosen_buyer_aud=chosen,alternative_seller=low.seller+1,
                        alternative_market_aud=low.cost,alternative_buyer_aud=risk[alternative],
                        alternative_gain_aud=gain,better_offer=gain>EPS,over_cent=gain>.01))
    return out


def run_one(args):
    root,ds,off,seed,cfg = args
    data = prepare(ds,off,seed)
    hw = hardware(ds,off)
    rows = []
    detail = []
    for arm in ARMS:
        c = cfg[arm]
        info = dict(dataset=ds,offset=off,seed=seed,arm=arm)
        raw = root/'runs'/f'{ds}_{off}'/str(seed)/arm
        saved = json.loads((raw/'verified.json').read_text())
        assert saved['verified']
        checks, seen = {}, {}
        agents = [Observer(dc,c['policy'],deepcopy(c)) for dc in range(4)]
        for a in agents:
            a.checks = checks
            a.seen = seen
        x = frame_for(data,c)
        t = Engine(x,hw,cpu_capacity(hw[2]),off,seed,agents,c,c['signal']).run()
        assert len(t)==len(saved['hashes'])==8
        for name,table in t.items():
            f = raw/(name+'.parquet')
            assert digest(f)==saved['hashes'][f.name]
            pd.testing.assert_frame_equal(table,pd.read_parquet(f),check_exact=True,check_dtype=False)
        o = t['orders'].query('time>=0')
        assert len(checks)==len(o)
        np.testing.assert_equal(o.feasible_start.to_numpy(float),
                                np.asarray([checks[i] for i in o.job_id],float))
        j = t['jobs'].query('outsourced')
        soft = j.booking=='soft'
        missed = j.start!=j.target
        assert not ((~soft)&missed).any()
        results = choices(info,seen,c,seed)
        detail.extend(results)
        assert c['risk_mode']!='risk' or len(results)==(o.valid>=2).sum()
        rows.append(dict(**info,checked=len(checks),checked_tables=len(t),
            no_witness=o.feasible_start.isna().sum(),normal_reclassified=(
                (o.route=='normal') & o.originally_rescue).sum(),
            reclassified_beyond_day=((o.route=='normal') & o.originally_rescue &
                                     (o.feasible_start-o.time>24)).sum(),
            signed=len(j),firm=(~soft).sum(),soft=soft.sum(),missed_soft=(soft&missed).sum(),
            customer_miss=(j.status!='on_time').sum(),customer_fines=j.fine.sum(),
            service_credits=j.credit.sum(),zero_price=(j.unit_price==0).sum(),
            zero_price_termination=((j.unit_price==0)&(j.status=='terminated')).sum(),
            risk_comparisons=len(results),
            rejected_better=sum(r['better_offer'] and not r['accepted'] for r in results),
            accepted_better=sum(r['better_offer'] and r['accepted'] for r in results),
            over_cent=sum(r['over_cent'] for r in results)))
    return rows,detail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root',type=Path,nargs='?',default=ROOT)
    ap.add_argument('--workers',type=int,default=12)
    args = ap.parse_args()
    root = args.root.resolve()
    out = root/'extra'
    if out.exists():
        raise FileExistsError('Use a fresh replay root to protect previous output: '+str(out))
    cfg = json.loads((root/'runs/configs.json').read_text())
    c = cfg['risk']
    tasks = [(root,ds,off,seed,cfg) for ds,offsets in c['windows'].items()
             for off in offsets for seed in c['seeds']]
    rows,detail = [],[]
    with ProcessPoolExecutor(args.workers) as pool:
        for paths,offers in pool.map(run_one,tasks):
            rows.extend(paths)
            detail.extend(offers)
    p,q = pd.DataFrame(rows),pd.DataFrame(detail)
    m = p.drop(columns=['dataset','offset','seed']).groupby('arm').sum()
    r,choice,soft = m.loc['risk'],m.loc['choice'],m.loc['soft']
    n = r.rejected_better+r.accepted_better
    out.mkdir()
    p.to_csv(out/'by_path.csv',index=False)
    m.to_csv(out/'by_arm.csv')
    q.to_csv(out/'buyer_choices.csv',index=False)
    doc = f"""# 对照检查　可行时隙与采购选择

对 proof、risk、choice、soft 四组的 {len(p)} 条完整轨迹进行只读回放，覆盖 {int(p.checked.sum()):,} 次正式到达。按站点独立扫描 CPU 与 GPU 的预约起止事件，合并同一时刻的资源变化，从最后一个保护冲突的结束时刻起逐段排除不可行区间。算法没有调用生产日历的空档搜索。用同一决策前视图复算最早可行开工时刻，含找不到时隙的判定，全部一致。{int(p.checked_tables.sum())} 张原始表全部逐项复核一致。此检查使用同一组可见预约与保护记录，不能排除预约输入本身的建模偏差。

## 买方能选到最低预计成本的报价吗

risk 组有 {int(r.risk_comparisons)} 次收到至少两份有效报价。平台先按成交款、传输费、点估迟交成本之和排名。买方只接受或拒绝第一名。事后比较当时买方可见的全部有效报价，按原 buyer_cost 函数和原历史样本重算。拒绝时以原本地回退成本为基准，成交时以第一名的风险调整成本为基准。询价费已经发生，对同一笔订单的可选方案相同。

- {int(r.rejected_better)} 次拒绝第一名后，另有报价的预计成本比本地低。
- {int(r.accepted_better)} 次接受第一名后，另有报价的预计成本更低。
- 两类共 {int(n)} 次，占 {n/r.risk_comparisons*100:.2f}%。差值判据为超过 0.000001 AUD，其中 {int(r.over_cent)} 次超过 0.01 AUD。只评估同轮预计差额，没有重新撮合或重跑不同成交选择的后续轨迹，不能当成实际利润提升。

## 预约和赔付

风险组 {int(r.normal_reclassified)} 次询价从原补救口径改归普通，其中 {int(r.reclassified_beyond_day)} 次首个符合交期的候选开工时刻在 24 小时以后。平台可行性查到合同交期，示例策略的开工候选范围只到未来 24 小时。

choice 组 {int(choice.soft)} 笔软预约中有 {int(choice.missed_soft)} 笔未在预约时刻启动。全软对照为 {int(soft.missed_soft)}/{int(soft.soft)}。两组签约集合不同，选择模式同成本优先硬预约，剩余软预约可能集中在相对紧张的场景。不可按原始比例直接推断预约制度的因果效应。

风险组外单的客户罚金合计 {r.customer_fines:.2f} AUD，跨中心赔付 {r.service_credits:.2f} AUD，占 {100*r.service_credits/r.customer_fines:.2f}%。其中 {int(r.zero_price)} 笔外单成交单价为零，{int(r.zero_price_termination)} 笔零价单终止。零价合同没有可用于计算赔付的基数。合计范围为四个测试窗、五个随机种子的回放次数，不代表独立原始订单数。

by_path.csv 记录逐轨迹检查，by_arm.csv 为组内总量，buyer_choices.csv 仅列三组启用风险决策且有多份有效报价的订单，中心编号为 1–4。单轮重算只读取买方当时能看到的合同、历史分布和卖方报价，未使用真实时长和未来成交情况。合同比较输出仅供离线分析。

在项目根目录运行以下命令。参数为已有 runs 完整回放的父目录，输出到其下新建的 extra 目录，若已存在则拒绝覆盖。

    source coupled/benchmark_v2/env.sh
    python -m arena_v5.audit_extra arena_v5 --workers 12

独立复跑后可将第二行中的目录替换为对应新回放目录。
"""
    (out/'README.md').write_text(doc)
    print('PASS',int(p.checked.sum()),'arrival checks',int(p.checked_tables.sum()),'tables')
    print(m.to_string())


if __name__=='__main__':
    main()
