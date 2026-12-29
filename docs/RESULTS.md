# 如何读结果

## 先确定分析单位

**单家轮换。** 每条路径只改变一家中心，另外三家保留自己的策略并随环境响应。实验 A 的 `target` 是观察中心编号，`profit` 是这一家的经营利润，`rival_profit` 是另外三家的平均利润，`sys_` 开头的列覆盖四家。每个窗口有 7 种策略 × 5 个种子 × 4 个位置，共 140 条路径。

**四家同策。** 四家一起采用同一方法。六项主指标中的利润是四家平均值。四家交易的内部收支相互抵消，个别中心的得失可能被平均值掩盖。应将[整体市场表现](../coupled/arena_v82/results/eight_self.csv)和[单家轮换](../coupled/arena_v82/results/eight_rotation.csv)分开看。

## 六项主指标

| 指标 | 计算口径 | 统计对象和单位 |
|---|---|---|
| 经营利润 ↑ | 本地及公共合同收入 + 代工收入 + 补偿收入 − 委托付款 − 补偿支出 − 电费 − 传输费 − 询价费 − 罚金 | 每家独立记账。四家同策表取四家平均，AUD/窗口 |
| 单位按时交付成本 ↓ | 全部电费及外部传输费 ÷ 按时交付的原始参考卡时 | 全市场，AUD/GPU·h。分母为零记缺失 |
| 按时工作量覆盖率 ↑ | 按时完成的原始参考卡时 ÷ 全部到达参考卡时 | 全市场，%。流标与失败仍在分母 |
| GPU 利用率 | 168 小时内实际占用卡时 ÷（168 × 四家物理 GPU 数） | 全市场，%。高利用率也可能伴随积压 |
| 系统峰值负荷 ↓ | 取各时段背景负荷与四家实际功率之和的最大值 | 电网，MW |
| 计划线路越限率 ↓ | 纠偏前计划越限的线路时段对数 ÷（37 条受监测线路 × 672 个 15 分钟时段） | D 组电网，%。实际潮流另行校验 |

单笔参考工作量等于真实参考时长乘 GPU 数。正式窗口前 24 小时只用于预热，经营账本包含 168 小时收单和 192 小时无新单清尾的成本。利用率、峰值与计划越限率看收单窗口。代码见[指标汇总](../coupled/arena_v6/half_market/runner.py)与[独立复算](../coupled/arena_v7/verify_all.py)。

## V6 的七条曲线

![四个独立窗口中七种方法的公共订单累计毛利](../coupled/arena_v6/paper_adaptations/results/round_charts/seven_methods/overview_seven.png)

横轴每一轮是一笔公共客户询价，包含流标。纵轴将四家最终结算的公共订单收入扣除对应的 SLA 罚金、直接增量电费，按原询价顺序累加。它不包含本地业务、完整空载电费和代工净收支，成交时也还未必能获得最终回报。图中使用 V6 首轮结果，V7 以后动作约束已经改变。

| 数据 | 汇总 | 逐轮曲线 |
|---|---|---|
| Kestrel H100 | [所有方法终值](../coupled/arena_v6/paper_adaptations/results/round_charts/seven_methods/endpoints_aud.csv) | [W1](../coupled/arena_v6/paper_adaptations/results/round_charts/seven_methods/Kestrel_W1_seven.csv) · [W2](../coupled/arena_v6/paper_adaptations/results/round_charts/seven_methods/Kestrel_W2_seven.csv) |
| Alibaba Spot A100 | [逐种子结果](../coupled/arena_v6/paper_adaptations/results/summary/market_seeds.csv) | [W1](../coupled/arena_v6/paper_adaptations/results/round_charts/seven_methods/Alibaba_W1_seven.csv) · [W2](../coupled/arena_v6/paper_adaptations/results/round_charts/seven_methods/Alibaba_W2_seven.csv) |

在 Kestrel W2，FP 和 DRON 平均共同成交 797.7 笔，FP 在其中 98.05% 的订单上成交价更高。只把 DRON 原来以 0.10 中标的中心改报 0.40，并固定其他报价和抽签规则，约 2.99% 仍能中标。这个单轮条件实验不推算后续队列影响，也不证明已达到均衡。见[共同成交单拆解](../coupled/decision_review/v6_public/matched.csv)和[单步重定价](../coupled/decision_review/v6_public/price_replay.csv)。

## 怎样复查

在根目录执行 `make verify`。脚本根据逐中心汇总逐条核对内部收支、利润、利用率和均值，并对每个策略对照重新构造五个种子的配对利润差。95% 区间采用自由度 4 的 t 区间。这些重复衡量同一任务样本的种子不确定性，跨时间差异要另看 W1 和 W2。独立运行原始逐单审计还需要本地回放日志。
