"""Two-hour acceptance fixture. Run from coupled/ via python arena_v1/exact.py.

The public forecasts below are supplied synthetic worlds. No seller has a
reference to the owner's private fallback or the true sealed envelopes.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import math
import numpy as np
from market import Bid, bayes, choose, eligible_costs, expected_values
from planning import ask_cost


@dataclass(frozen=True)
class Fixture:
    customer: float = 200.
    owner: int = 2
    cards: int = 1000
    duration: int = 1
    slots: tuple = (14, 15)
    due: int = 16
    hard: int = 17
    transfer_fee: float = 4.
    quote_fee: float = 1.
    success: float = .8
    expected_rate: float = .08
    menu: tuple = (.07, .08, .09)
    # Only the current order is studied. DC4's reservation excludes the order.
    installed: tuple = (1000, 1000, 2000, 1000)
    reserved: tuple = (0, 0, 0, 1000)
    seed: int = 101
    prior: tuple = (.70, .30)
    cheap_given_model: tuple = (.12, .42)
    dc1_forecast: tuple = (.08, 15)
    dc3_forecast_support: tuple = ((.07,14), (.09,14))


@dataclass(frozen=True)
class LoadWorld:
    """Explicit synthetic forecast of load and response, not a view of private queues."""
    base: tuple = (.25,.30,.20,.25)
    external: float = 2.25
    limit: float = 4.
    rates: tuple = (60.,80.)
    backup_rate: float = 180.
    additional_j: tuple = (.50,.80,.50,.50)
    local_l: float = .50
    move_cost: float = 10.


def request_cost(fee, probability, execution, transfer, fallback):
    if not 0 <= probability <= 1 or min(fee, execution, transfer) < 0:
        raise ValueError("Invalid request parameters")
    return ask_cost(fallback,fee,probability,execution+transfer)


def clear(c, world, executor=None, start=None, l_start=14):
    """Transport constrained two-source dispatch, at one hour per slot."""
    load=np.repeat(np.array(world.base)[:,None],2,axis=1)
    load[2,c.slots.index(l_start)]+=world.local_l
    if executor is not None:
        load[executor-1,c.slots.index(start)]+=world.additional_j[executor-1]
    demand=world.external+load.sum(axis=0)
    imported=np.minimum(demand,world.limit)
    reserve=demand-imported
    prices=np.where(reserve>1e-12,world.backup_rate,world.rates)
    assert np.allclose(demand,imported+reserve) and np.all(imported<=world.limit)
    bill=load@prices
    expense=bill.copy()
    expense[2]+=world.move_cost*(l_start!=c.slots[0])
    return dict(executor=executor,start=start,l_start=l_start,power=load.tolist(),
                demand=demand.tolist(),imports=imported.tolist(),reserve=reserve.tolist(),
                price=prices.tolist(),bill=bill.tolist(),expense=expense.tolist())


def replan(c, world, award):
    """The only flexible pre-existing task is L. Its owner minimizes its own expense."""
    rows=[clear(c,world,award.bidder,award.start,t) for t in c.slots]
    return min(rows,key=lambda row:row["expense"][2]),rows


def bid(c, agent, price, start):
    return Bid(agent,price,start,start+c.duration,c.cards,c.cards*c.duration)


def register(c, agent, forecast):
    """A registration screen using only own free inventory and forecast scenarios."""
    spare=c.installed[agent-1]-c.reserved[agent-1]
    held=[c.cards if agent==3 and t==c.slots[0] else 0 for t in c.slots]
    base=clear(c,forecast)["expense"][agent-1]
    feasible=[]
    for u,t in enumerate(c.slots):
        if spare-held[u]<c.cards or t+c.duration>min(c.due,c.hard):
            continue
        trial=bid(c,agent,max(c.menu),t)
        cost=replan(c,forecast,trial)[0]["expense"][agent-1]-base
        if trial.payment > cost:
            feasible.append(t)
    return tuple(feasible)


def predicted_winners(own, rival):
    """Toy beliefs assign full acceptance and equal transfer terms to all bids."""
    return eligible_costs([rival] if own is None else [own,rival],math.inf,lambda _:0.)


def decision(c, agent, slots, opponent_bids, probabilities, forecast):
    """Enumerate ties exactly, without drawing from the live market RNG."""
    actions=[None]+[bid(c,agent,p,t) for p in c.menu for t in slots]
    profits=np.empty((len(opponent_bids),len(actions)))
    chance=np.zeros_like(profits)
    branches=[]
    for k,rival in enumerate(opponent_bids):
        for i,action in enumerate(actions):
            possible=predicted_winners(action,rival)
            draws=[]
            for award in possible:
                response,_=replan(c,forecast,award)
                income=award.payment if award.bidder==agent else 0.
                cost=response["expense"][agent-1]
                draws.append(dict(award=asdict(award),l_start=response["l_start"],
                                  price=response["price"],income=income,cost=cost,profit=income-cost))
            profits[k,i]=np.mean([v["profit"] for v in draws])
            chance[k,i]=np.mean([v.bidder==agent for v in possible])
            branches.append(dict(world=k,action=i,branches=draws))
    values=expected_values(probabilities,profits)
    best=int(np.argmax(values))
    items=[dict(action=asdict(x) if x else None,win=float(np.dot(probabilities,chance[:,i])),
                increment=float(values[i])) for i,x in enumerate(actions)]
    return actions[best],dict(chosen=items[best],actions=items,prior_scenarios=list(map(float,probabilities)),
                               scenarios=[asdict(r) for r in opponent_bids],profits=profits.tolist(),
                               branches=branches)


def evidence(candidate, rivals, model_probs, observed):
    """Marginalize the winner event over latent rival bids and uniform ties."""
    probabilities=[]
    for rival in rivals:
        possible=predicted_winners(candidate,rival)
        matches=[all(getattr(w,k)==v for k,v in observed.items()) for w in possible]
        probabilities.append(sum(matches)/len(possible))
    return np.asarray(model_probs) @ np.array(probabilities)


def run(c=Fixture()):
    world=LoadWorld()
    # DC2 freezes the forecast L profile when valuing its own fallback.
    forecast=LoadWorld()
    old=clear(c,forecast)
    local=[clear(c,forecast,c.owner,t) for t in c.slots]
    owner=c.owner-1
    local_cost=[r["expense"][owner]-old["expense"][owner] for r in local]
    fallback=min(local_cost)
    expected=request_cost(c.quote_fee,c.success,c.cards*c.duration*c.expected_rate,c.transfer_fee,fallback)
    ask=expected<fallback
    # All seller decisions are computed before the actual envelopes are opened.
    registration={dc:register(c,dc,LoadWorld()) for dc in (1,3,4)} if ask else {}
    participants=[dc for dc in registration if registration[dc]]
    if participants != [1,3]:
        raise ValueError("The supplied two-bidder belief table requires DC1 and DC3")
    prior=np.array(c.prior)
    cheap=np.array(c.cheap_given_model)
    models=np.stack([cheap,1-cheap],axis=1)
    scenarios=[bid(c,1,p,t) for p,t in c.dc3_forecast_support]
    q1,a1=decision(c,1,registration[1],[bid(c,3,*c.dc1_forecast)],[1.],LoadWorld())
    q3,a3=decision(c,3,registration[3],scenarios,prior@models,LoadWorld())
    bids=[q for q in (q1,q3) if q is not None]
    if any(x.finish>c.due or x.finish>c.hard or x.start not in registration[x.bidder] for x in bids):
        raise ValueError("Malformed sealed envelope")
    best=eligible_costs(bids,fallback,lambda _:c.transfer_fee)
    winner=choose(best,np.random.default_rng(c.seed))
    if winner is None:
        raise ValueError("Numerical fixture did not clear")
    revealed=dict(bidder=winner.bidder,price=winner.price,start=winner.start)
    likelihood=evidence(q3,scenarios,models,revealed)
    posterior=bayes(prior,likelihood)
    q3_next,a3_next=decision(c,3,registration[3],scenarios,posterior@models,LoadWorld())
    state,options=replan(c,world,winner)
    # The physical fee settles only after the chosen one-hour slot finishes.
    paid=winner.payment if winner.finish<=c.hard else 0.
    changes=np.array(clear(c,world)["expense"])-np.array(state["expense"])
    changes[owner]+=c.customer-paid-c.transfer_fee-c.quote_fee
    changes[winner.bidder-1]+=paid
    without_inquiry=c.customer-fallback
    return dict(case=asdict(c),network=asdict(world),old=old,local=local,local_cost=local_cost,
                fallback=fallback,expected=expected,ask=ask,registration=registration,participants=participants,
                DC1=a1,DC3=a3,owner_costs={q.bidder:q.payment+c.transfer_fee for q in bids},
                winner=asdict(winner),public=revealed,paid=paid,alternatives=options,physical=state,
                change=changes.tolist(),sum_change=float(sum(changes)),
                vs_local=float(changes[owner]-without_inquiry),
                likelihood=likelihood.tolist(),posterior=posterior.tolist(),DC3_updated=a3_next)


def checks(r):
    """Expected values are isolated here. No expected constant is read by run()."""
    rows=[]
    def check(stage,label,expected,actual,unit=""):
        if isinstance(expected,(list,tuple,int,float)) and not isinstance(expected,bool):
            ok=np.shape(expected)==np.shape(actual) and np.allclose(expected,actual,rtol=0,atol=1e-9)
        else:
            ok=actual==expected
        rows.append(dict(stage=stage,item=label,expected=expected,actual=actual,unit=unit,ok=bool(ok)))
    def action(stage,p,t):
        return next(d for d in r[stage]["actions"] if d["action"] and d["action"]["price"]==p
                    and d["action"]["start"]==t)
    c=r["case"]
    check("订单","GPU 数",1000,c["cards"],"卡")
    check("订单","执行时长",1,c["duration"],"h")
    check("订单","合约交期与硬截止",[16,17],[c["due"],c["hard"]],"h")
    check("订单","客户收入",200,c["customer"],"AUD")
    check("订单","传输费与询价费",[4,1],[c["transfer_fee"],c["quote_fee"]],"AUD")
    check("电网","合计固定负荷",3.25,r["network"]["external"]+sum(r["network"]["base"]),"MW")
    check("发包","DC2 基础电费",42,r["old"]["bill"][1],"AUD")
    check("发包","早、晚时段本地增量电费",[180,174],r["local_cost"],"AUD")
    check("发包","最优本地回退",174,r["fallback"],"AUD")
    check("发包","预期询价成本",103,r["expected"],"AUD")
    check("发包","发起询价",True,r["ask"])
    check("登记","公布参与者编号",[1,3],r["participants"])
    check("登记","DC4 放弃",True,not r["registration"][4])
    check("DC1","对手报价和开工",[.08,15],[r["DC1"]["scenarios"][0][k] for k in ("price","start")])
    check("DC1","同价中标概率",.5,action("DC1",.08,14)["win"])
    for slot,cost in [(14,30),(15,40)]:
        item=action("DC1",.07,slot)
        ix=r["DC1"]["actions"].index(item)
        cost0=r["DC1"]["branches"][0]["branches"][0]["cost"]
        cost1=r["DC1"]["branches"][ix]["branches"][0]["cost"]
        check("DC1",f"{slot} 时承接增量电费",cost,cost1-cost0,"AUD")
    check("DC3","对手报 0.09 的概率",.79,r["DC3"]["prior_scenarios"][1])
    for stage,arr in [
            ("DC1",[(.09,14,0),(.08,14,25),(.07,15,30),(.07,14,40)]),
            ("DC3",[(.07,15,44.75),(.08,14,39.50),(.08,15,47.40),(.09,15,27.65)]),
            ("DC3_updated",[(.07,15,42.50),(.08,15,42.00),(.09,15,24.50)])]:
        for price,when,gain in arr:
            check(stage,f"报价 {price:.2f}，{when} 时开工的预期增量利润",gain,action(stage,price,when)["increment"],"AUD")
    for key,best in [("DC1",[.07,14]),("DC3",[.08,15]),("DC3_updated",[.07,15])]:
        check(key,"最优报价和开工",best,[r[key]["chosen"]["action"][k] for k in ("price","start")])
    check("成交","DC1、DC3 综合成本",[74,84],[r["owner_costs"][k] for k in (1,3)],"AUD")
    check("成交","中标方编号",1,r["winner"]["bidder"])
    check("成交","锁定计费量",1000,r["winner"]["hours"],"GPU·h")
    check("成交","一价合同履约付款",70,r["paid"],"AUD")
    early,late=r["alternatives"]
    check("调度","L 不动时需求",[4.25,3.25],early["demand"],"MW")
    check("调度","L 不动时进口",[4.,3.25],early["imports"],"MW")
    check("调度","L 不动时备用",[.25,0],early["reserve"],"MW")
    check("调度","L 不动时 DC3 成本",142,early["expense"][2],"AUD")
    check("调度","L 移动时 DC3 成本",78,late["expense"][2],"AUD")
    check("调度","DC3 错峰节省",64,early["expense"][2]-late["expense"][2],"AUD")
    check("调度","J 和 L 实际开工",[14,15],[r["physical"][k] for k in ("start","l_start")],"h")
    for k,expected,label,unit in [("demand",[3.75,3.75],"最终需求","MW"),
            ("reserve",[0,0],"最终备用","MW"),("price",[60,80],"最终电价","AUD/MWh"),
            ("bill",[65,42,68,35],"实际电费","AUD")]:
        check("调度",label,expected,r["physical"][k],unit)
    check("利润","四中心相对无 J 利润增量",[40,125,-20,0],r["change"],"AUD")
    check("利润","合计利润增量",145,r["sum_change"],"AUD")
    check("利润","DC2 相对不询价本地方案",99,r["vs_local"],"AUD")
    check("更新","观测中标事件的似然",[.12,.42],r["likelihood"])
    check("更新","后验权重",[.4,.6],r["posterior"])
    check("更新","下一轮对手报 0.09 的概率",.70,r["DC3_updated"]["prior_scenarios"][1])
    return rows


def main():
    result=run()
    rows=checks(result)
    out=Path(__file__).resolve().parent/"outputs"/"exact"
    out.mkdir(parents=True,exist_ok=True)
    (out/"trace.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    (out/"checks.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2,allow_nan=False))
    def show(value):
        if isinstance(value,(tuple,list)):
            return " / ".join(show(v) for v in value)
        return f"{value:.9g}" if isinstance(value,float) else str(value)
    text=["# 确定性双时段验收","",
          "合成案例用于验收市场行为和模型更新。两时段各一小时，报价为 AUD/GPU·h。"
          "DC1 和 DC3 使用外生给定的对手情景，预期对方承接时 L 的持有者会按成本重新排程。"
          "DC2 做询价决定时保留 L 原时段的参考负荷。卖方只假定本例候选价格均能被接受，"
          "没有取得 DC2 的私有回退值。",
          "", "反事实中的同价分支等概率展开。每个情景都重新计算放弃时的电费。"
          "DC3 的 64 AUD 节约取有 J 时的两个排程比较，−20 AUD 增量取没有 J 的运营状态比较。"
          "公开的胜者、单价和承诺时段用于贝叶斯更新。", "",
          "|阶段|核查项|预期|运行|单位|状态|","|---|---|---:|---:|---|---|"]
    for row in rows:
        text.append("|"+"|".join(show(row[k]) for k in ("stage","item","expected","actual","unit"))+
                    ("|通过|" if row["ok"] else "|失败|"))
    (out/"acceptance.md").write_text("\n".join(text)+"\n")
    if not all(row["ok"] for row in rows):
        raise AssertionError([row for row in rows if not row["ok"]])
    print(f"Exact fixture passed {len(rows)} checks. {out}")


if __name__=="__main__":
    main()
