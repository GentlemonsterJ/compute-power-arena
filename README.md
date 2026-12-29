# Compute Power Arena

**四家独立 GPU 算力中心如何竞价、履约和用电？** 这个项目用 Kestrel H100 和 Alibaba Spot A100 的作业记录驱动两个独立市场。每家中心有自己的资源、客户、队列和账本。四家既能竞争公共订单，也能把已经签约的本地订单委托给同行。

[新服务器会话交接](SESSION_HANDOFF.md) · [最新单中心实验](coupled/experiment_a/README.md) · [模型和方法](docs/METHODS.md) · [数据与回放](docs/DATA.md) · [指标与结果](docs/RESULTS.md) · [发布范围](docs/RELEASE.md)

## 用哪组结果回答问题

| 研究问题 | 对照设计 | 入口 |
|---|---|---|
| 一家中心利用对手的历史成交价能多赚多少？ | 每次只替换一家，依次轮换四个位置。其余三家使用 Park、FP、EWA | [实验 A](coupled/experiment_a/README.md) · [逐路径结果](coupled/experiment_a/results/paths.csv) |
| 单家换策略和四家同时换策略有何区别？ | 在统一报价精度下分别运行两种市场 | [V8.2 单家轮换](coupled/arena_v82/results/eight_rotation.csv) · [四家同策](coupled/arena_v82/results/eight_self.csv) |
| 参与竞价、报价和经营权限如何影响结果？ | 分开比较只定价与开放经营动作 | [V7 报告](coupled/arena_v7/REPORT.md) · [V8 报告](coupled/arena_v8/REPORT.md) |
| 为什么有的市场几乎全部成交，毛利却很低？ | 将各方法的公共订单按相同窗口、种子和任务配对 | [V6 七方法](coupled/arena_v6/paper_adaptations/results/summary/RESULTS.md) · [重定价检查](coupled/decision_review/v6_public/price_replay.csv) |
| 早期论文方法分别优化什么？ | 将单边竞价、双边算力交易和用电博弈分组解读 | [方法索引与上游来源](docs/METHODS.md) |

## 快速运行

从仓库根目录执行。推荐 Linux、Python 3.11–3.13、GNU Make 和支持 C++17 的编译器。下列示例和汇总核验只需要 CPU，无需下载数据、模型或申请 API 密钥。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-arena.txt
make demo
make verify
```

- `make demo` 在 8 笔合成订单上运行报价、资源校验、反向一价拍卖、电网计算与结算。预期成交 7 笔，另 1 笔无人参与。示例固定候选开工时段，便于复核。
- `make verify` 对账历史实验 A 的 560 条回放汇总、2,240 份中心账本及 24 个利润差区间，并核对 V6 的 28 条曲线终值。
- `make test-arena` 运行无需历史数据的算电与竞价测试。装有 C++17 编译器时，`make check` 还会编译早期市场模拟器，运行其单元测试并检查结果表。
- 使用真实工作负载时，请按[数据指南](docs/DATA.md)从[魔搭私有数据集](https://www.modelscope.cn/datasets/zjhfdu/compute-power-arena-data)恢复输入，先做短回放。历史版本部分脚本依赖原实验日志或训练权重，具体边界见[发布说明](docs/RELEASE.md)。

## 从一次单中心实验开始

在实验 A 中，报价器在同一组候选价上决策。比较使用全部已公开成交价和仅保留自身中标价时，观察中心的利润如何变化。其他中心的私有成本、队列和落标报价保持不可见。

| 测试窗口 | 观察中心获单变化（笔） | 公共订单直接贡献变化（AUD） | 经营利润变化（AUD） |
|---|---:|---:|---:|
| Kestrel W1 | +55.35 | −99.49 | −189.47 |
| Kestrel W2 | +128.25 | +132.50 | +89.48 |
| Alibaba W1 | +0.55 | +6.05 | +8.38 |
| Alibaba W2 | 0 | 0 | 0 |

每个种子先平均四个观察位置，再平均种子 101–105。Kestrel 两个窗口都多接了订单，利润变化方向相反。[查看分种子记录](coupled/experiment_a/results/diff_seeds.csv)和[配对区间](coupled/experiment_a/results/paired_ci.csv)。

![四个窗口内观察中心利用历史成交价产生的利润变化](coupled/experiment_a/历史成交价的利润影响.png)

## 数据边界

D 组先筛选 5 分钟至 24 小时的单卡任务，再在时间块内分散提交。任务参考时长来自真实数据，合同、客户预算、运营商归属与供电网络包含仿真假设。澳洲 NSW1 历史数据提供外生电力信号。窗口编号 W1、W2 不代表连续自然周。结果只描述受控仿真，不能用来估计真实企业收入。

本仓库不提供原始任务、逐单私有日志、模型权重或第三方论文全文。保留了数据校验、方法实现、测试和经筛选的历史汇总。研究代码尚未指定对外开源许可证，第三方组件依照各自的条款使用。
