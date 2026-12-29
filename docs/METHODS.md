# 模型、方法与版本

## 一笔订单如何运行

1. 环境按仿真到达时刻生成请求。每个中心只收到自己的队列、资源与合同，以及当时已公布的市场记录。历史实际时长只供时钟推进、事后结算和已发布的历史样本使用。
2. 本地订单先由原签约中心判断是否询价。公共订单直接进入公开市场。两类业务使用同一批物理 GPU，客户收入、违约责任和代工收支分别记账。
3. 通过资源和时间校验的中心独立报名。平台公布名单，随后收取密封报价。公共市场按不超过客户预算的最低合同金额成交，同价按订单与种子抽签，赢家拿自己的报价。无人合格或超预算则流标。
4. 每个 15 分钟时段按 GPU 实际占用时长计算平均功率，叠加背景负荷后校核网络。中心在决策时用预测，结算时用实际运行记录。清尾期不再接收新订单。
5. 公开成交信息、已执行电费和履约结果分别在可见后反馈。事后裁判可以重算其他报价，在线报价器不能读取本轮对手的密封报价。

关键实现由[公共市场](../coupled/arena_v6/half_pricing/market.py)、[报价与合同](../coupled/arena_v6/half_pricing/terms.py)、[分时资源日历](../coupled/arena_v5/calendar_ops.py)、[电网](../coupled/benchmark_v2/gridbench.py)和[经营账本](../coupled/arena_v5/engine.py)组成。

## 哪些动作会变化

| 实验 | 可变的决策 | 固定的条件 |
|---|---|---|
| [实验 A](../coupled/experiment_a/run.py) | 观察中心的公共报价、报价时使用的价格历史 | 提前选好候选时段，采用同一报名、代工、排程、合同与 15 档报价规则 |
| [V8.2](../coupled/arena_v82/REPORT.md) | 公开信息、报价精度、机会成本与对手设置 | 组内配对，F 组用统一候选价 |
| [V8](../coupled/arena_v8/REPORT.md) | 成交价、开工承诺、电费预测对决策的影响 | 本地客户与公共市场规则 |
| [V7](../coupled/arena_v7/REPORT.md) | A 组只换定价，B 组按方法再开放经营动作 | 物理约束、平台校验和结算。单家轮换另行统计 |
| [V6](../coupled/arena_v6/paper_adaptations/results/summary/RESULTS.md) | 各适配方法原有的动作范围 | 同一 D 组输入，均衡 GPU 布局，约一半公共订单 |

独立目录 `experiment_a` 是最近的单中心实验。V7 的 A 组和 V8.2 的 A 阶段各有自己的配置，表格不能按字母直接合并。

## 竞价方法

| 方法 | 在项目中的作用 | 代码或来源 |
|---|---|---|
| Park | 依据增量成本和资源占用加价，部分组对齐到候选价 | [报价函数](../coupled/arena_v5/recent/pricing.py) |
| FP | 依据预设成本类型、预算分布、报名人数和同价概率，迭代计算报价响应 | [基础实现](../coupled/arena_v5/recent/fp.py) · [四家扩展](../coupled/arena_v6/half_market/four_fp.py) |
| EWA | 根据已结算的收益更新报价吸引力，按概率选择价档 | [卖方适配](../coupled/arena_v5/recent/adapter.py) · [上游论文](https://doi.org/10.1016/j.comnet.2024.110850) |
| MAHRL | V6 选择是否报价、条件开工和价格。V7 的定价对照缩小了动作范围 | [分层网络适配](../coupled/arena_v6/paper_adaptations/mahrl.py) · [证据范围](../coupled/arena_v6/paper_adaptations/sources/PROVENANCE.md) |
| DRON-D3QN、NFSP-D3QN | 分别采用对手特征编码、最佳响应与平均策略学习。按可核实的机制重建 | [实现](../coupled/arena_v6/paper_adaptations/opponent.py) · [来源说明](../coupled/arena_v6/paper_adaptations/sources/liu.md) |
| MAS-DecStream + FP | V6 由模型决定是否响应代工请求，公共客户定价沿用 FP | [应答器](../coupled/arena_v6/paper_adaptations/decstream.py) · [适配边界](../coupled/arena_v6/paper_adaptations/sources/mas.md) |
| 千问定价 | V7 以后单独测试模型直接选择公共报价，与 V6 的代工角色分开 | [可见信息和选项](../coupled/arena_v7/llm_client.py) |
| 历史统计报价 | 用可见成交事件估算竞争者的报价分布，在给定成本下比较候选价的预期贡献 | [分布估计](../coupled/arena_v82/prices.py) · [单中心对照](../coupled/experiment_a/config.json) |

## 早期复现

- [Da Costa 等](https://doi.org/10.1007/s10586-025-05300-5)采用合作分配及反向二价竞标。[论文数值对照](../results/original/paper_comparison.csv)区分论文、作者存档与本地值。[早期 GPU 适配](../src/environment/market.cpp)与[EWA 卖方](../src/agents/ewa.hpp)保留原来的市场口径。见[五指标](../tables/five_metrics/statistics.csv)和[EWA 汇总](../tables/ewa/means.csv)。
- [P2P-CSM](https://arxiv.org/abs/2606.04981)研究双边交易协调。[NDANE](https://doi.org/10.1016/j.egyai.2026.100949)研究网络协调定价和顺序最佳响应。分别见[交易实现](../coupled/src/p2p.py)、[用电博弈实现](../coupled/src/ndane.py)、[共网实验](../coupled/shared_grid/results/effects.csv)和[D 组窗口结果](../coupled/benchmark_v2/results/windows.csv)。[求解状态](../coupled/benchmark_v2/results/solver_flags.csv)保留了未收敛等诊断。不同电网、权限与合同下的原生结果应分组报告。
- 配电网参数参考[作者算例](https://doi.org/10.6084/m9.figshare.30575318.v1)。网络规模、供电条件和价格模型见[配置](../coupled/benchmark_v2/configs/gridbench.json)。上游附件、论文、独立作者仓库不随本项目分发。

## 可选神经网络依赖

基础示例与实验 A 无需 PyTorch。神经网络代码可在独立环境中使用[历史训练依赖](../coupled/arena_v6/paper_adaptations/requirements-train.txt)。请先在本地取得有权使用的 [MAHRL 作者代码](https://github.com/kokkinakis115/MHARL_Application_Placement)，将下面的目录换成该检出的路径。安装脚本只接收与归档 SHA-256 相符的 actor、critic 两个源文件，默认 Git 忽略这两个文件。

```bash
python tools/install_mahrl.py /path/to/MHARL_Application_Placement
source coupled/benchmark_v2/env.sh
python -m unittest arena_v6.paper_adaptations.test_opponent arena_v6.paper_adaptations.test_mahrl
```

只测 DRON 和 NFSP 时可以跳过安装与最后一个测试模块。训练入口分别见[V6](../coupled/arena_v6/paper_adaptations/runner.py)、[长训练](../coupled/arena_v6/paper_adaptations/long_run/fit.py)及[V7](../coupled/arena_v7/rl_train.py)。长训练扩展了历史池并采用验证集选模，比较训练长度时应对照同池的 `expanded10`。模型权重和推理环境需要另行准备。
