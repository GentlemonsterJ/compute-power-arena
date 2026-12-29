# 如何重建 D 组并复跑报价实验

发布版提供代码、配置、输入校验值和汇总统计。使用原始工作负载复跑需要自行取得相应数据的使用权。未提供逐单轨迹、历史训练权重或第三方模型。不要把原始数据、试验生成的订单或报价推入版本库。

## 从魔搭恢复已验证的数据

使用有权读取[私有数据集](https://www.modelscope.cn/datasets/zjhfdu/compute-power-arena-data)的魔搭账号。GitHub 和魔搭分别授权。在全新仓库根目录激活 Python 3.11 或更高版本的虚拟环境。用 `requirements-arena.txt` 安装算电仿真依赖。下面使用本次验证的魔搭 SDK 版本。

```bash
python -m pip install -r requirements-arena.txt 'modelscope==1.34.0' 'setuptools<81'
python - <<'PYTHON'
from getpass import getpass
from modelscope.hub.snapshot_download import dataset_snapshot_download

dataset_snapshot_download(
    'zjhfdu/compute-power-arena-data',
    local_dir='../compute-power-arena-data',
    token=getpass('魔搭 SDK 令牌，已登录可直接回车 > ') or None,
    max_workers=4,
)
PYTHON
python ../compute-power-arena-data/prepare.py --verify-only
python ../compute-power-arena-data/prepare.py --repo .
```

在交互终端输入[魔搭 SDK 令牌](https://modelscope.cn/my/myaccesstoken)。不要把令牌写进脚本、对话或版本库。数据集含 Kestrel 提取表、Kestrel 的预处理表及十份 D 组输入、NSW1 五分钟序列、说明、准备脚本和校验清单。共 17 个项目文件，`--verify-only` 校验其中的 14 个数据文件。

最后一条命令会从 [Alibaba 作者仓库固定版本](https://github.com/alibaba/clusterdata/tree/3858992ca41bf92082e6d6522ddf0bebd14e838b/cluster-trace-v2026-spot-gpu) 获取原表，按 SHA-256 校验，再调用仓库的 `release_inputs.py`。已有同版本原表时，可给最后一条命令追加 `--alibaba /path/to/job_info_df.csv`。脚本会优先复用目标目录中已匹配的原表，遇到不同的已有文件会停止。完成后确认输出含 `Verified both sources and all 20 paired D inputs.`。

通过这条路径恢复后，可跳过第 1、2 节。从仓库根目录运行 `source coupled/benchmark_v2/env.sh`，再执行第 3 节的短回放。若已有全部原始输入，直接从第 1 节开始，无需魔搭。

## 1. 准备三类输入

以下路径从仓库根目录计算。先按根目录 README 安装依赖，使用 Linux 和 Bash，在干净副本中运行。

| 本地文件 | 取得途径和筛选规则 | 复核规模 |
|---|---|---|
| `data/raw/01_Kestrel_GPU_202501.csv` | [Kestrel GPU Jobs](https://data.openei.org/submissions/8643) 2025 年 1 月已完成作业的项目提取表。取 `partition=gpu-h100`、`gpu_req=1`、`nodes_req=1` | 30,004 行中保留 9,868 行 |
| `data/raw/job_info_df.csv` | [Alibaba Spot GPU](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2026-spot-gpu)。取 Spot、A100-SXM4-80GB、单卡、单实例 | 466,867 行中保留 14,514 行 |
| `coupled/arena_time/aemo_5min.csv` 或下一节的本地 ZIP 目录 | [AEMO NEM 数据](https://www.aemo.com.au/energy-systems/electricity/national-electricity-market-nem/data-nem) 2025 年 1 至 6 月 NSW1 的五分钟电价及负荷 | 52,128 个时段，列为 `start,RRP,TOTALDEMAND` |

**Kestrel 文件是既有工程的二次提取表。** 已获授权的成员可从上述魔搭数据集取得同一版本。开放平台的整包下载不能直接改名使用。原来的提取、编号过程未随本项目交付。对照 [源表元数据](../coupled/arena_data_v3/data/sources.json) 检查两张表的文件名和 SHA-256。编号、行序或 CSV 编码改变都可能导致匹配失败。如果只有其他版本，应单独登记新的数据版本并重新验证，不能把偏离的结果当作原实验复现。

- Kestrel 还需要 `sample_no, submit_utc, end_utc, req_limit_s, runtime_s, processors_req, qos`。历史完成时间只用于判断报告当时是否已经可见。申报时限不等于 SLA。
- Alibaba 还需要 `job_name, submit_time, duration, cpu_request, organization`。`duration` 作为仿真的参考占用秒数，连续、单机、不可抢占是本项目假设。缺少可靠申报时限。
- 任务合同、等待容忍度、预算、归属、罚金、容量和配电网络均含仿真设置。NSW1 作为外部基价和需求输入，电网是模拟网络。这些轨迹没有共同的真实交易历史。

## 2. 构造输入

在仓库根目录执行以下命令一次。若已具备五分钟 CSV，使用第一种方式。

```bash
source coupled/benchmark_v2/env.sh
# 当前目录已切换至 coupled/
python release_inputs.py
```

若只有 AEMO 原始月度档案，在同一 `coupled/` 工作目录改用下列命令。参数指向包含 `2025/` 子目录的本地目录。

```bash
python release_inputs.py --aemo-root "$AEMO_ROOT"
```

此模式需要 [AEMO 校验清单](../coupled/inputs/aemo_hashes.json) 中 2025 年前六个月的 DISPATCHPRICE、DISPATCHREGIONSUM 共 12 个 ZIP。保留 NSW1、RUNNO=1、INTERVENTION=0，将原结算时间向前移五分钟作为区间起点，不截断负价。ZIP 读取器使用 Python 3.11 或更高版本的 `hashlib.file_digest`。

[准备脚本](../coupled/release_inputs.py) 在本地生成两套来源表、打散后的完整表及 20 份包含预热订单的 D 组 Parquet。先复用历史时长预测和合同函数生成输入，再按 [固定摘要](../coupled/release_inputs.json) 验证。摘要保留行序、ID 和所有被比较的列，数值按小数点后八位规范化，以兼容不同 Parquet 写入器。源 CSV 和电价文件仍按字节校验。生成后会写入本地 Parquet 文件对应的 `benchmark_v2/inputs/cohorts.csv` 和 `provenance.sha256`。请在独立副本运行，勿提交本地生成的清单。

D 组在独立时间块里分散到达，再离线选取参考时长为 300–86,400 秒的作业。这改变了突发性和长尾，评价对象仅为该受控子集。参考时长不进入在线报价。GPU 数量来自预热前的 168 小时校准期，留出 48 小时报告缓冲。用该期总参考卡时除以 168 和 0.75 并向上取整，最少四张卡。该目标不保证测试期实际利用率为 75%。

| 窗口 | 偏移（小时） | 预热订单 | 测试订单 | 公共订单 | GPU 总数 |
|---|---:|---:|---:|---:|---:|
| Kestrel W1 | 288 | 464 | 1,660 | 830 | 111 |
| Kestrel W2 | 552 | 55 | 1,604 | 802 | 110 |
| Alibaba W1 | 1,320 | 54 | 266 | 133 | 7 |
| Alibaba W2 | 2,160 | 159 | 1,927 | 963 | 8 |

W1、W2 是窗口编号。每条正式路径先预热 24 小时，随后收单 168 小时，再清尾 192 小时。V6 及后续主实验按预热和测试分段将订单近似均分给四家，再将测试订单中的一半向下取整划入公共市场。准备表的原始归属列不代表这一最终分配。GPU 在四站间近似均分。种子 101–105 是同一批订单的配对重复。

## 3. 实验 A

以下命令均从已激活上节环境的 `coupled/` 目录执行。该组只替换一家中心的公共报价策略，其他三家按顺序采用 Park、FP、EWA。报价前先锁定可执行时段，其他决策规则共用。无需 GPU、神经网络或大模型。

```bash
python -m experiment_a.run --smoke --workers 4
python -m unittest -v experiment_a.test_a
python -m experiment_a.analyze --smoke --workers 2
```

成功时最后一条命令应核对 14 条 24 小时回放、987 次公共邀请、3,168 份报价及 88 条观察中心的影子报价记录。正式回放依赖本次验证产生的指纹，按以下顺序执行。

```bash
python -m experiment_a.run --workers 4
python -m experiment_a.analyze --workers 2
python -m experiment_a.overlap
python -m experiment_a.export
```

正式设计为 7 种报价策略 × 4 个窗口 × 5 个种子 × 4 个观察位置，共 560 条路径。逐单文件写入 `experiment_a/runs/`，聚合表写入 `experiment_a/results/`，可能更新同名汇总文件。原始回放按配置指纹复用，独立复验请使用新的工作副本。绘图部分需要系统可用的 Noto Sans SC 字体。检查逐路径的 `focal_profit` 时，应与同一观察中心比较，四家均值另计。

## 4. 其他策略和旧档案

- V7、V8、V8.2 会在运行后核对订单输入。旧轨迹存在时继续逐列对比。缺失时读取本版输入摘要，保留对编号、顺序、归属、合约和真实参考时长的核验。摘要仅在路径结束后提供给校验器。
- 以下命令用 V8.2 的 F 组执行两套工作负载的短回放。此处四家使用同一种策略，与实验 A 轮换观察中心的设计不同。

```bash
python -m arena_v82.run F --actors model park fp ewa --smoke --workers 4
```

- V8.2 的 A10 还需逐表比对 V8 的 joint 轨迹。可先运行 `python -m arena_v8.run smoke --arms joint` 和 `python -m arena_v8.run main --arms joint`，再启动对应实验。V8 的 v7_fp 分支另需先生成 V7 A 组的 FP 完整轨迹。早期版本的归档审计和旧图表可能还依赖未随仓库提供的历史文件。
- 神经网络的 V7 公共报价入口检查 `trained.json` 及四个 `dc1.pt` 到 `dc4.pt` 文件的来源和哈希。MAHRL 使用 `arena_v7/rl_fit/<dataset>/<seed>/`，DRON 和 NFSP 使用 `arena_v6/paper_adaptations/long_run/results/<method>/fit/<dataset>/<seed>/`。经营动作实验另需 `arena_v7/business_fit/`。MAHRL 的网络组件取自[作者仓库](https://github.com/kokkinakis115/MHARL_Application_Placement)，版本见[来源记录](../coupled/arena_v6/paper_adaptations/sources/PROVENANCE.md)。仅加载来自可信来源且有权使用的权重。
- 千问分支需要具备相应模型和本地推理服务，通过 `V7_SOCKET` 连接。上述 CPU 实验不会访问该服务。历史训练结果与本次源码发布验证分开解读。
