"""Read-only drilldown for one rolling decision. All output under examples/."""
from pathlib import Path
from zipfile import ZipFile
import argparse
import json
import numpy as np
import pandas as pd
from numpy.lib import format as fmt

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "config.json").read_text())
METHODS = CFG["methods"]
OUTER_ND = "round outer inner_count last_change_mw line_violation_mw voltage_violation_pu max_w max_m"
INNER_ND = "round outer inner max_change_mw"
OUTER_P2P = "round outer inner_count change_mw last_primal_gpu_h last_dual last_price_spread admm_ok_raw gap_gpu_h"
INNER_P2P = "round outer inner primal_gpu_h dual price_spread"


def select_round(root, number):
    frames = {m: pd.read_csv(root/m/"rounds.csv", float_precision="round_trip") for m in METHODS}
    if number == "first":
        eligible = set(range(1, CFG["hours"]+1))
        for m, f in frames.items():
            ok = (f.phase == "test") & (f.converged == 1)
            if m == "P2P-CSM":
                ok &= f.trades >= 2
            eligible.intersection_update(f.loc[ok, "round"])
        if not eligible:
            raise ValueError("此窗口不存在三种方法均收敛且至少转出两单的轮次，请指定数值轮号。")
        r = int(min(eligible))
    else:
        r = int(number)
    if not 1 <= r <= CFG["hours"]:
        raise ValueError(f"决策轮应在 1 至 {CFG['hours']} 之间，清尾阶段没有新决策。")
    return frames, r


def iteration_slice(zf, key, start, count, cols):
    """Read only the requested rows of a compressed C-order NumPy matrix."""
    with zf.open(key + ".npy") as fp:
        if fmt.read_magic(fp) != (1, 0):
            raise ValueError("expected .npy 1.0 from run.py")
        (n, width), fortran, dt = fmt.read_array_header_1_0(fp)
        if fortran or dt.hasobject or width != len(cols) or start+count > n:
            raise ValueError("Unexpected iteration matrix layout")
        stride = width * dt.itemsize
        if count:
            # ZipExtFile.seek() may otherwise inflate much of the archive into memory.
            skip = start * stride
            while skip:
                b = fp.read(min(skip, 1024**2))
                if not b:
                    raise EOFError(key)
                skip -= len(b)
        data = fp.read(count*stride)
        out = pd.DataFrame(np.frombuffer(data, dtype=dt).reshape(count, width), columns=cols)
        for k in ("round", "outer", "inner", "inner_count"):
            if k in out:
                out[k] = out[k].astype(int)
        return out


def iterations(f, out, method, rounds, r):
    nd = method == "NDANE"
    files = [("outer", "hist", OUTER_ND if nd else OUTER_P2P),
             ("inner", "inner_trace", INNER_ND if nd else INNER_P2P)]
    with ZipFile(f/"iterations.npz") as z:
        for stem, key, labels in files:
            start = int(rounds[stem].iloc[:r-1].sum())
            n = int(rounds[stem].iloc[r-1])
            a = iteration_slice(z, key, start, n, labels.split())
            assert a["round"].eq(r).all()
            if stem == "outer":
                outer = a
                assert (a.outer == np.arange(1, n+1)).all()
                if not nd:
                    a["admm_used"] = a.inner_count > 0
            else:
                sizes = outer.inner_count.to_numpy()
                assert n == sum(sizes)
                np.testing.assert_array_equal(a.outer, np.repeat(outer.outer, sizes))
                np.testing.assert_array_equal(a.inner, np.arange(1,n+1)-np.repeat(sizes.cumsum()-sizes, sizes))
            a.to_csv(out/f"{method}_{stem}.csv", index=False, encoding="utf-8-sig")


def read_slice(file, idx, meter=False):
    # Copy just the selected rows so that the rest of each array can be released.
    with np.load(file, allow_pickle=False) as z:
        return {k: z[k][slice(4*idx, 4*idx+4) if meter and k!="plan_ratio" else idx].copy()
                for k in z.files}


def unpack_plan(a, site, orders, t, method):
    h = len(a["x"])
    i, j = np.triu_indices(4, 1)
    baseline = dict(shift=np.zeros((h,4)), flex=np.zeros((h,4)))
    for key in baseline:
        baseline[key][::2] = a[key]
    z = baseline["shift"]
    signed = z.copy()
    signed[1::2] = -z[::2]
    step = np.repeat(np.arange(h), 4)
    coords = np.tile(np.arange(4), h)
    plan = pd.DataFrame(dict(relative_h=step, test_h=step+t, apply_now=(step==0),
        dc=coords+1, capacity=site.capacity.to_numpy()[coords],
        forecast_nsw_demand_mw=a["forecast_demand"][step],
        forecast_nsw_price=a["forecast_price"][step],
        new_h=a["forecast_input"][:,:,0].ravel(), new_mobile_h=a["forecast_input"][:,:,1].ravel(),
        new_flexible_h=a["forecast_input"][:,:,2].ravel(),
        reserved_h=a["book"].ravel(), expected_old_h=a["expected_old"].ravel(),
        request_h=a["request"].ravel(), mobile_h=a["mobile"].ravel(),
        shift_limit_h=baseline["flex"].ravel(), shift_out_h=z.ravel(),
        shift_net_out_h=signed.ravel(), initial_mw=a["x0"].ravel(),
        plan_mw=a["x"].ravel(), decision_price=a["lam"].ravel()))
    np.testing.assert_allclose(a["x"][0], site.plan_mw)
    np.testing.assert_allclose(a["lam"][0], site.decision_price)
    if method == "NDANE":
        plan["coordinated_base"] = a["a"].ravel()
        plan["reserve_premium"] = a["premium"].ravel()
        for n in range(4):
            plan[f"gamma_dc{n+1}"] = a["gamma"][:,:,n].ravel()
            plan[f"reserve_jac_dc{n+1}"] = a["reserve_jacobian"][:,:,n].ravel()
    ix = np.repeat(np.arange(h), 6)
    s = a["w"].ravel()
    price = a["price"].ravel()
    di, dj = np.tile(i+1, h), np.tile(j+1, h)
    # Solver price may be nonzero for an unused edge. Assignment is first-hour only.
    active = np.abs(s)>1e-8
    assigned = a["assigned"]
    buyers = np.where(s>0, di, dj)
    sellers = np.where(s>0, dj, di)
    chosen = orders[orders.outsourced & (orders.arrival>=t)]
    counts = np.zeros((4,4), int)
    estimate = np.zeros((4,4))
    spend = np.zeros((4,4))
    for o in chosen.itertuples():
        edge = (o.owner-1, o.executor-1)
        counts[edge] += 1
        estimate[edge] += o.est
        spend[edge] += o.unit_price*o.contract
    np.testing.assert_allclose(estimate, assigned, atol=1.e-9)
    count = (counts[i,j]+counts[j,i])
    traded = np.zeros(len(s),bool)
    traded[:6] = count>0
    assert np.all(active[traded])
    for u,v,p in zip(buyers[traded], sellers[traded], price[traded]):
        k = chosen[(chosen.owner==u) & (chosen.executor==v)]
        assert len(k)
        np.testing.assert_allclose(k.unit_price,p)
    def only_now(x):
        return np.r_[x,np.full(len(s)-6,np.nan)]
    edge_table = pd.DataFrame(dict(relative_h=ix, test_h=ix+t, apply_now=(ix==0),dc_i=di, dc_j=dj,
        signed_buy_i_h=s, planned_active=active, plan_buyer=np.where(active,buyers,np.nan),
        plan_seller=np.where(active,sellers,np.nan), solver_price_raw=price,
        planned_price=np.where(active,price,np.nan), assigned_orders=only_now(count),
        assigned_est_h=only_now(assigned[i,j]+assigned[j,i]),
        contract_amount_aud=only_now(spend[i,j]+spend[j,i]),
        locked_trade_price=np.where(traded,price,np.nan)))
    return plan, edge_table


def unpack_meter(a, details, site, t):
    dc = np.tile(np.arange(4),4)
    tick = np.repeat(np.arange(4),4)
    electricity = a["meter_mw"]*a["price"]/4
    np.testing.assert_allclose(electricity.sum(0),site.electricity,atol=1e-10)
    np.testing.assert_allclose(a["occupancy"].mean(0),site.busy_h,atol=1e-10)
    buses = np.array(details["grid"]["buses"])
    perdc = pd.DataFrame(dict(test_h=t+tick/4,minute=15*tick,dc=dc+1,bus=buses[dc],
        occupied_cards=a["occupancy"].ravel(),power_mw=a["meter_mw"].ravel(),
        energy_mwh=a["meter_mw"].ravel()/4,price=a["price"].ravel(),
        electricity_aud=electricity.ravel(),local_backup_mw=a["local"].ravel(),
        voltage_pu=a["voltage"][tick,buses[dc]-1], base_price=a["external"][tick,1]))
    grid = pd.DataFrame(dict(test_h=t+np.arange(4)/4,minute=np.arange(4)*15,
        nsw_demand_mw=a["external"][:,0],base_price=a["external"][:,1],
        background_mw=a["base"],dc_mw=a["meter_mw"].sum(1),import_mw=a["utility"],
        shared_backup_mw=a["common"],local_backup_mw=a["local"].sum(1),backup_mw=a["backup"],
        supply_cost_aud=a["cost"]*.25))
    lines = pd.DataFrame(dict(test_h=t+np.repeat(np.arange(4),37)/4,
        line=np.tile(np.arange(1,38),4),limit_mw=a["limits"].ravel(),
        pre_backup_mw=a["flow"].ravel(),post_backup_mw=a["actual_flow"].ravel(),
        pre_backup_pct=100*a["ratio"].ravel(),post_backup_pct=100*a["actual_ratio"].ravel(),
        first_hour_plan_pct=100*np.tile(a["plan_ratio"],4)))
    nodes = pd.DataFrame(dict(test_h=t+np.repeat(np.arange(4),33)/4,bus=np.tile(np.arange(1,34),4),
        pre_voltage_pu=a["pre_voltage"].ravel(),actual_voltage_pu=a["voltage"].ravel()))
    return perdc, grid, lines, nodes


def job_events(f, t, market):
    orders = pd.read_parquet(f/"jobs.parquet")
    orders = orders[(orders.arrival<t+1) & (orders.settled>=t)].copy()
    orders["cohort"] = np.select([orders.arrival<0, orders.arrival<t],["warm","prior"],default="new")
    orders["locked_trade_price"] = orders.unit_price.where(orders.outsourced)
    orders["this_hour_gpu_h"] = (orders.end.clip(upper=t+1)-orders.start.clip(lower=t)).clip(lower=0).fillna(0)
    orders["settled_now"] = orders.settled<t+1
    orders["trade_payment_now_aud"] = orders.payment.where(orders.settled_now & (orders.arrival>=0),0)
    np.testing.assert_allclose(orders.this_hour_gpu_h.sum(), market.busy_h, atol=1e-8)
    np.testing.assert_allclose(orders.trade_payment_now_aud.sum(),market.bought,atol=1e-8)
    assert (orders.cohort=="new").sum()==market.arrivals
    assert ((orders.cohort=="new") & orders.outsourced).sum()==market.trades
    events = []
    for name in ["arrival","ready","start","end","settled"]:
        selection = orders[(orders[name]>=t) & (orders[name]<t+1) & (orders[name]<=orders.settled)]
        for j in selection.itertuples():
            stamp = getattr(j,name)
            label = name
            if name=="settled":
                label = "settled_" + j.status
            elif name=="arrival":
                label = "arrival_" + ("delegated" if j.outsourced else ("deferred" if j.delay else "local"))
            events.append((stamp, (stamp-t)*60, j.job_id, j.cohort, j.owner, j.executor,label))
    timeline = pd.DataFrame(events,columns="test_h minute job_id cohort owner executor event".split())
    return orders, timeline.sort_values("test_h", kind="stable")


def describe(path, ds, off, seed, r, bundle):
    lines = [f"# D 组 {ds} 窗口 {off} h · 种子 {seed} · 第 {r} 轮",
        "", f"测试周的 [{r-1}, {r}) 小时，折合数据起点后 [{off+r-1}, {off+r}) 小时。三种方法沿各自历史独立推进。每轮用当时可见信息生成 24 小时计划，只下达首小时决策。整单执行按事件推进，每 15 分钟清算一次电费。所有货币为 AUD。",
        "", "## 从计划到实际执行", "",
        "|方法|到达|计划交易卡时|实际转单数|消耗额度卡时|本时段交付/终止|电费|四站合计利润|外层次数|内层总次数|收敛|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for row in bundle["market"].itertuples():
        lines.append(f"|{row.method}|{row.arrivals}|{row.plan_trade_h:.4f}|{row.trades}|{row.assigned_h:.4f}|{row.completed}/{row.failed}|{row.electricity:.4f}|{row.profit:.4f}|{int(row.outer)}|{int(row.inner)}|{'是' if row.converged else '否'}|")
    lines.extend(["", "每小时的客户收入与外包传输费按到达入账，电费按实际功率结算，内部服务款和罚金按交付或终止时间入账。利润包括此前测试订单在本时段产生的收支。同一时段的到单和交付可能属于不同订单。预热残留计入占卡及实际电费，未计入测试客户收入和罚金。负电价可能导致负电费。",
        "", "## 本轮各站", "",
        "|方法|站点|期初排队/运行|新单|转出/转入|计划/实际平均 kW|决策/实际均价 AUD/MWh|本时段利润|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for c in bundle["centers"].itertuples():
        lines.append(f"|{c.method}|DC{c.dc}|{c.backlog}/{c.running}|{c.arrivals}|{c.sent}/{c.received}|{1000*c.plan_mw:.3f}/{1000*c.power_mw:.3f}|{c.decision_price:.2f}/{c.price:.2f}|{c.profit:.4f}|")
    lines.extend(["", "## 本轮转单的最终结果（事后查询）", ""])
    q = bundle["jobs"]
    q = q[(q.cohort=="new") & q.outsourced]
    if q.empty:
        lines.append("本轮没有发生整单转移。")
    else:
        lines.extend(["|订单|签约→执行|预计/计费/实际时长 h|锁定单价 AUD/卡时|最终交付状态|最后结算轮号|实际内部支付 AUD|",
                      "|---|---|---:|---:|---|---:|---:|"])
        for j in q.itertuples():
            lines.append(f"|{j.job_id}|DC{j.owner}→DC{j.executor}|{j.est:.4f}/{j.contract:.4f}/{j.actual:.4f}|{j.unit_price:.6f}|{j.status}|{int(j.settled)+1}|{j.payment:.6f}|")
    lines.extend(["", "## 原始记录怎么读", "",
        "- market.csv、centers.csv 保留原始逐轮和逐中心字段。profit 是当轮发生额，cumulative_profit 为测试开始至本轮末累计值。各中心决策电价是规划使用的电价，实际均价为四段算术均值。电费逐段用功率乘价格乘 0.25 计算。",
        "- 各方法的 *_outer.csv、*_inner.csv 依次保存本轮全部原始外层和内层残差，按 outer 对齐。NDANE 的内层为逐站顺序最佳响应，每步记录最大功率变化 MW。外层记录原网最大线路与电压越限及权重。P2P 外层记录计划变化和本次 ADMM 末步，内层记录双边数量不平衡、对偶变化及价格分歧。无 ADMM 调用时 inner_count 为 0，admm_used 为 False，原档案中的残差 0 和成功占位值 1 不表示求解过。P2P-Local 内层文件只有表头。档案没有每一步完整策略向量，不能从残差还原中间报价。",
        "- plan.csv 每站 24 行。relative_h 从 0 起算，apply_now 为真的四行对应本小时。new_h 是历史预测，request_h 包括结转。flex 以 shift_limit_h 表示，成对小时之间移出的卡时记作 shift_out_h。NDANE 的 gamma 和 reserve_jac 每行依次给出本站对四站功率的价格灵敏度。nd_weights.csv 保存原始 W、M 对角项。",
        "- edges.csv 每方法每小时六条边，signed_buy_i_h 为正时 i 从 j 买。solver_price_raw 是原始协调值，空边也可能非零。planned_price 仅显示绝对计划量大于 1e-8 卡时的边。仅本轮首小时实际转单后 locked_trade_price 才有值，空白表示无成交价格。后 23 小时的实际转单栏均留空。计划额度按预计卡时抵扣，成功交付按锁价和合同卡时支付，终止不付款。",
        "- jobs.csv 保留与本轮重叠的全部订单及事后完整生命周期。warm、prior、new 分别为预热、测试前轮、本轮到达。unit_price 的非交易零值保留自原日志，应读取 locked_trade_price 区分未成交。this_hour_gpu_h 是本轮执行区间交集。events.csv 给出本轮到达决策、最早就绪、启动、释放和最终结算的时间线，同一时刻不推断内部事件先后。",
        "- meter.csv 是分站 15 分钟计量，grid.csv 是同一时段供电平衡，lines.csv 为 37 条约束的备用前后负载率，第一小时计划值在四个计量段重复展示。1–32 为原 IEEE 33 线路，33 为公共接口，34–37 依次为四站接口。voltages.csv 是 33 节点电压。",
        "- 参考时长 actual、后续状态 status、实际结算及当轮电表仅供事后分析。所有时间戳均相对测试开始，以小时为单位，minute 是本轮内分钟。价格单位为 AUD/MWh，双边算力价格单独采用 AUD/GPU·h。",
        "", "## 重新导出", "", "在项目根目录运行", "", "```bash", "source coupled/benchmark_v2/env.sh",
        f"python benchmark_v2/extract_round.py --dataset {ds} --offset {off} --seed {seed} --round {r}", "```",
        "", "也可以将轮号改为 first，定位三种方法均收敛且 P2P-CSM 至少转出两单的最早一轮。该筛选只用于查看示例，不影响全样本统计。"])
    (path/"README.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def export(ds, off, seed, number):
    if off not in CFG["windows"][ds]:
        raise ValueError(f"{ds} 应选择 {CFG['windows'][ds]} 中的窗口")
    root = ROOT/"runs"/f"{ds}_{off}"/str(seed)
    frames, r = select_round(root, number)
    out = ROOT/"examples"/f"{ds}_{off}_{seed}_r{r:03d}"
    out.mkdir(exist_ok=True,parents=True)
    data = {}
    t = r-1
    for method, rounds in frames.items():
        f = root/method
        details = json.loads((f/"done.json").read_text())
        assert details["rounds"]==CFG["hours"]
        market = rounds.iloc[[t]]
        assert market["round"].iat[0]==r
        site = pd.read_csv(f/"centers.csv",float_precision="round_trip")
        site = site[site["round"]==r].sort_values("dc")
        iterations(f, out, method, rounds, r)
        orders, events = job_events(f,t,market.iloc[0])
        plans = read_slice(f/"plans.npz", t)
        plan, links = unpack_plan(plans, site, orders, t, method)
        meters = read_slice(f/"meter.npz", t, True)
        dc, grid, lines, nodes = unpack_meter(meters, details, site, t)
        items = dict(market=market,centers=site,jobs=orders,events=events,plan=plan,edges=links,
                     meter=dc,grid=grid,lines=lines,voltages=nodes)
        if method=="NDANE":
            items["nd_weights"] = pd.DataFrame(dict(relative_h=np.arange(24),
                **{f"{k}_{j+1}": plans[k][:,j] for k in ("W","M") for j in range(plans[k].shape[1])}))
        for name, df in items.items():
            if "method" not in df:
                df.insert(0,"method",method)
                df.insert(1,"round",r)
            data.setdefault(name,[]).append(df)
    bundle = {name:pd.concat(frames,ignore_index=True) for name,frames in data.items()}
    for name, df in bundle.items():
        df.to_csv(out/(name+".csv"),index=False,encoding="utf-8-sig")
    prop = ROOT/"results/proposals.parquet"
    if prop.exists():
        # Post-run, exact replay of the planning state. Never used for online actions.
        z = pd.read_parquet(prop,filters=[("dataset","=",ds),("offset","=",off),("seed","=",seed),("round","=",r)])
        for m, row in z.groupby("method"):
            index = bundle["market"].query("method==@m").iloc[0]
            assert len(row)==int(index["inner" if m=="NDANE" else "outer"])
            row.dropna(axis=1,how="all").to_csv(out/(m+"_proposals.csv"),index=False,encoding="utf-8-sig")
    describe(out,ds,off,seed,r,bundle)
    if prop.exists():
        with (out/"README.md").open("a",encoding="utf-8") as f:
            f.write("\n## 规划迭代的单独回放\n\n*_proposals.csv 使用本轮冻结的决策输入重新求解。最终计划、迭代次数和全部残差已逐项核对。NDANE 每行是一轮四站顺序应答后的前两小时功率。P2P 每行是一次外层更新，记录实际提交时段的四站计划 MW、电价 AUD/MWh、推迟量 GPU·h 和六对中心的交易提议。signed_h_ij 为正代表 i 向 j 买入服务，负值为相反方向。mu_ij 是该外层的算力价格估计，零交易时不作成交价解读。内层 ADMM 单步仅记录残差。\n")
    print(out.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="按窗口、种子和决策轮导出三方法原始记录")
    parser.add_argument("--dataset",choices=CFG["windows"],default="kestrel")
    parser.add_argument("--offset",type=int,help="测试窗起点，默认该数据集首个窗口")
    parser.add_argument("--seed",type=int,choices=CFG["seeds"],default=101)
    parser.add_argument("--round",default="first",help="1–168 或 first")
    args = parser.parse_args()
    offset = CFG["windows"][args.dataset][0] if args.offset is None else args.offset
    export(args.dataset,offset,args.seed,args.round)
