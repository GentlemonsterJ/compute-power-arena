"""Read-only audit of the previous B75 networks. Run from coupled/ with PYTHONPATH=shared_grid:."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from pypower.case30 import case30

from src.grid import C, Radial, Transmission

OUT = Path(__file__).resolve().parent
EPS = 1e-9


def topology33(net):
    # Independently trace paths from each bus to the root; no inverse or PTDF.
    lines = np.asarray(net.cfg["branch"])
    assert len(lines) == 32 and len(net.limits) == 32
    assert (net.limits > 0).all() and (lines[:, 3:5] >= 0).all()
    parent = {int(v) - 1: (int(u) - 1, i) for i, (_, u, v, *_) in enumerate(lines)}
    assert set(parent) == set(range(1, 33))
    paths = np.zeros_like(net.D)
    for j in range(1, 33):
        node = j
        while node:
            node, edge = parent[node]
            assert paths[edge, j] == 0
            paths[edge, j] = 1
    np.testing.assert_allclose(paths, net.D, rtol=0, atol=1e-12)
    assert np.array_equal(paths[0], np.r_[0, np.ones(32)])
    np.testing.assert_equal(np.where(paths[:, net.b].min(axis=1) > 0)[0], [0])
    assert np.isclose(net.dist.sum(), 1)
    return pd.DataFrame({
        "branch": lines[:, 0].astype(int), "source": lines[:, 1].astype(int),
        "target": lines[:, 2].astype(int), "limit_MW": net.limits,
        "resistance_ohm": lines[:, 3], "reactance_ohm": lines[:, 4],
        "background_fraction": paths @ net.dist,
        **{f"path_DC{k+1}": paths[:, b].astype(int) for k, b in enumerate(net.b)}
    })


def topology30(net):
    raw = case30()["branch"]
    assert len(raw) == 41 and (raw[:, 10] == 1).all() and (raw[:, 3] > 0).all()
    assert (raw[:, 5] > 0).all() and np.isclose(net.dist.sum(), 1)
    edges = net.edges - 1
    cuts = []
    for j in range(len(raw)):
        # A cut upstream of ALL centers must disconnect ALL from all generators.
        reachable = set(net.gb)
        while True:
            before = len(reachable)
            for h, (u, v) in enumerate(edges):
                if j != h and (u in reachable or v in reachable):
                    reachable.update((u, v))
            if len(reachable) == before:
                break
        cuts.append(sum(b not in reachable for b in net.b))
    assert max(cuts) < len(net.b)
    return pd.DataFrame({
        "branch": np.arange(1,len(raw)+1), "source": net.edges[:, 0],
        "target": net.edges[:, 1], "rate_A_MVA_as_MW": net.limits,
        "reactance_pu": raw[:, 3], "disconnected_DCs_if_removed": cuts,
        **{f"dflow_load_DC{k+1}_slack1": -net.ptdf[:, b] for k,b in enumerate(net.b)}
    })


def nameplate(ds):
    # No contract, user, auction, trace runtime or result file is needed.
    cfg = C[ds]
    stats = json.loads(Path(f"inputs/{ds}_stats.json").read_text())
    n = round(stats["mean"] / 0.75)
    q = np.asarray(C["capacity_weights"]) * n
    count = q.astype(int)
    count[np.argsort(count - q)[: n - count.sum()]] += 1
    pue = np.array(C["pue"])
    idle = count * (cfg["idle_gpu_kW"] + C["it_per_card_kW"]) * pue / 1e3
    full = count * (cfg["tdp_kW"] * C["active_tdp"] + C["it_per_card_kW"]) * pue / 1e3
    return (cfg["days"] + C["tail_days"]) * 24, idle, full


def audit33(net, bg, x, rrp):
    f, v = net.network(bg, x)
    # Nodal balance with a source injection at 1, checked independently of D.
    loads = bg.copy()
    loads[:, net.b] += x
    residual = -loads.copy()
    residual[:, 0] += loads.sum(1)
    lines = np.array(net.cfg["branch"])
    for j, (_, u, b, r, z) in enumerate(lines):
        u, b = int(u)-1, int(b)-1
        residual[:, u] -= f[:, j]
        residual[:, b] += f[:, j]
        q = bg @ net.D[j] * C["power_factor_tangent"]
        drop = (r * f[:, j] + z * q) / net.cfg["kV"]**2
        np.testing.assert_allclose(v[:, u] - v[:, b], drop, atol=1e-12, rtol=0)
    np.testing.assert_allclose(residual, 0., atol=1e-12)
    margin = net.limits[0] - bg[:, 1:].sum(axis=1)
    np.testing.assert_allclose(net.limits[0] - f[:, 0], margin - x.sum(axis=1), atol=1e-12, rtol=0)
    assert np.max(np.abs(f) - net.limits) < 0
    assert v.min() > net.lo and v.max() <= net.hi
    # Audit the variable contribution without subtracting near-identical RRP values.
    w = np.full_like(f, C["nd"]["W"])
    m = np.full_like(v, C["nd"]["M"])
    a, gamma = net.params(bg, rrp, w, m)
    price = net.nodal(bg, x, rrp, w, m)[:, net.b]
    inc = (gamma @ x[:, :, None])[:, :, 0]
    np.testing.assert_allclose(price, a + inc, atol=1e-10, rtol=0)
    return dict(grid=33, max_loading_pct=100*np.max(np.abs(f)/net.limits),
                max_node_imbalance_MW=np.max(abs(residual)), min_voltage_pu=v.min(), max_voltage_pu=v.max(),
                feeder1_min_available_before_DC_MW=margin.min(), max_increment_rate_AUD_per_MWh=inc.max(),
                max_gamma_offdiag=np.max(gamma*(1-np.eye(len(net.b)))))


def audit30(net, bg, x):
    gen, f, lmp = net.opf(bg, x)
    _, _, base_lmp = net.opf(bg, 0*x)
    residual = -bg.copy()
    residual[:, net.b] -= x
    residual[:, net.gb] += gen
    for j, (u, b) in enumerate(net.edges):
        residual[:, u-1] -= f[:, j]
        residual[:, b-1] += f[:, j]
    np.testing.assert_allclose(residual, 0., atol=EPS)
    assert gen.min() >= -EPS and (gen - net.cap).max() < EPS
    assert np.max(np.abs(f) - net.limits) < 0
    # Validate center LMPs via derivative of optimal generation cost at
    # the 3 representative load levels. Reference price is NOT differentiated.
    sample = np.argsort(bg.sum(axis=1))[[0, len(bg)//2, -1]]
    def objective(xnew):
        g, _, _ = net.opf(bg[sample], xnew)
        return (g*g*net.cost[:,0]+g*net.cost[:,1]).sum(axis=1)
    errors = []
    for i, b in enumerate(net.b):
        h = np.eye(len(net.b))[i] * 1e-4
        grad = (objective(x[sample]+h) - objective(x[sample]-h)) / 2e-4
        errors.append(np.max(np.abs(grad - lmp[sample,b])))
    assert max(errors) < 1e-5
    return dict(grid=30, max_loading_pct=100*np.max(np.abs(f)/net.limits),
                max_node_imbalance_MW=np.max(abs(residual)),
                max_increment_rate_AUD_per_MWh=np.max(abs(lmp-base_lmp)),
                max_LMP_spread_AUD_per_MWh=np.max(np.ptp(lmp,axis=1)),
                lmp_finite_difference_error=max(errors))


def main():
    res = []
    aemo = pd.read_csv("inputs/aemo.csv",parse_dates=["hour"])
    assert aemo.hour.is_monotonic_increasing and (aemo.hour.diff().dropna() == pd.Timedelta(hours=1)).all()
    assert aemo.hour.dt.year.eq(2025).all() and (aemo.TOTALDEMAND >= 0).all()
    radial, mesh = Radial(), Transmission()
    topology33(radial).to_csv(OUT / "paths33.csv",index=False)
    topology30(mesh).to_csv(OUT / "branches30.csv",index=False)
    for d in ["kestrel","alibaba"]:
        T, idle, full = nameplate(d)
        assert T <= len(aemo)
        demand, rrp = aemo.TOTALDEMAND.to_numpy()[:T], aemo.RRP.to_numpy()[:T]
        for n, net in [(30, mesh), (33, radial)]:
            bg = demand[:,None]*C[f"base{n}_MW_at_10000"]*net.dist/1e4
            for name, mw in [("idle",idle), ("full",full)]:
                x = np.broadcast_to(mw,(T,len(mw)))
                details = audit33(net,bg,x,rrp) if n==33 else audit30(net,bg,x)
                res.append(dict(dataset=d, load=name, hours=T, DC_sum_MW=mw.sum(),
                                background_peak_MW=bg.sum(axis=1).max(), **details))
    frame = pd.DataFrame(res)
    frame.to_csv(OUT / "network_audit.csv",index=False)
    report = f"""# 原电网接入和供电约束审计

本审计独立构造四中心 B75 容量下的同时空闲和同时满载端点，不使用任何任务成交或历史执行结果。输入为 `configs/model.json`、`configs/ieee33.json`、`inputs/*_stats.json`、`inputs/aemo.csv` 和 PYPOWER 的 case30。NSW1 小时数据从 {aemo.hour.iloc[0].date()} 至 {aemo.hour.iloc[-1].date()}，各组分别取起始 792 和 3,816 小时，均含 48 小时清尾。GPU 忙载按 TDP 的 {C["active_tdp"]:.0%}，沿用机房基础功率与各中心 PUE。

## IEEE 33

该径向电网有 32 条有向支路，额定值 {radial.limits.min():.1f} 至 {radial.limits.max():.1f} MW，电压范围 {radial.lo:.2f} 至 {radial.hi:.2f} p.u.。沿父节点逐一回溯得到的路径矩阵与原关联矩阵求逆结果一致。20、5、33、24 号节点共同经过的支路只有 1→2，该支路每增加 1 MW 中心功率就增加 1 MW 正向潮流。

背景负荷为 NSW1 的 TOTALDEMAND 乘 {C["base33_MW_at_10000"]}/10000，按附录节点百分比归一化后分摊。1 号节点有 {radial.dist[0]:.6%} 的本地背景负荷，不经过 1→2。该支路原始剩余容量为 {radial.limits[0]:.1f} MW 减 2 至 33 号节点背景之和。若以独立 0→1 供电接口校核全部负荷，接口潮流为全部背景加中心负荷。给定已扣背景的配额 F 时，直接检查中心功率之和 ≤ F。再从 F 扣任何背景都会低估可用容量。

原版协调价按 λ = α_DC + Γx 计算。初始 W、M 的对角值均为 10⁻¹⁰，采用完整潮流与电压偏差平方的边际值，无功只进入电压校核。此处的价格增量为同一背景下最大 Γx，保留非对角项，用矩阵形式复核了逐节点定价。原始支路与电压在这两个负荷端点均不越限，故不触发外层增权。

## IEEE 30

旧 GPU 实验采用 30 节点、41 条线路的网状 DC-OPF，接入 4、13、17、24 号节点。case30 的 RATE_A 为 {mesh.limits.min():.0f} 至 {mesh.limits.max():.0f} MVA，直流模型按同值 MW 限制有功。{len(mesh.gb)} 台机组总容量 {mesh.cap.sum():.0f} MW，13 号节点有机组。逐条删除线路后检查到各电源的可达性，没有一条线路切断所有中心与所有电源的联系。

背景负荷为 NSW1 的 TOTALDEMAND 乘 {C["base30_MW_at_10000"]}/10000，按 case30 有功需求比例分摊。反馈价为 NSW1 基价加有、无中心负荷两次最优潮流的节点边际价之差。发电成本沿用旧版 {C["price30_scale"]} 倍系数，属于模拟设定。逐节点检查发电与潮流平衡，并对各中心在最低、中位及最高背景负荷下增加和减少 0.0001 MW，中心差分核对最优成本导数。原端点场景的节点边际价最大横向差为 {frame.max_LMP_spread_AUD_per_MWh.max():.6f} AUD/MWh。

## 两种负荷端点

|轨迹|电网|负载|中心合计 MW|最高线载 %|最低电压 p.u.|1→2 最小余量 MW¹|最大价格增量 AUD/MWh²|
|---|---|---|---:|---:|---:|---:|---:|
"""
    for r in frame.itertuples():
        v = f"{r.min_voltage_pu:.6f}" if r.grid==33 else "—"
        f = f"{r.feeder1_min_available_before_DC_MW:.6f}" if r.grid==33 else "—"
        mode = "空闲" if r.load=="idle" else "满载"
        report += f"|{r.dataset}|{r.grid}|{mode}|{r.DC_sum_MW:.8f}|{r.max_loading_pct:.3f}|{v}|{f}|{r.max_increment_rate_AUD_per_MWh:.6g}|\n"
    report += f"""
¹ 原 33 节点首支路，仅扣下游背景，尚未扣中心实际耗电。  
² 端点相对于无中心负荷的模拟边际价变化。两种电网定价模型和背景规模不同，不做收益排名。

33 节点模型的负荷、路径和阻抗均非负，背景无功固定，GPU 增量功率因数为 1。对每个小时，所有可行 GPU 忙卡数得出的正向潮流不大于满载值，电压不低于满载值且不高于空闲值。由此可验证原网络在该 B75 范围内的安全性。这一结论只适用于已有背景序列和线性模型，未覆盖新增共享接口、任意扩容或交流暂态。

本次最大逐节点有功不平衡为 {frame.max_node_imbalance_MW.max():.3g} MW，30 节点机组最优成本差分导数与节点价的最大差为 {frame.lmp_finite_difference_error.max():.3g} AUD/MWh。`network_audit.csv` 保存端点检查值，`paths33.csv` 列出路径和逐支路背景比例，`branches30.csv` 保存限额、单支路移除检查和 1 号节点平衡下的负荷转移系数。

在 coupled 目录运行 `PYTHONPATH=shared_grid:. python shared_grid/audit_network.py` 可重建以上结果。
"""
    (OUT/"network_audit.md").write_text(report, encoding="utf-8")
    print(frame.to_string(index=False))


if __name__=="__main__":
    main()
