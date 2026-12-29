# MAS-DecStream Responder（单轮适配，Qwen3.5-2B 与 FP）

**复现范围**　[Lajili 和 Brahmi 的预印本](https://arxiv.org/pdf/2608.12371#page=4) §IV、Listing 1 和表 II 将接单决策与确定性资源校核分开。[作者 README](https://github.com/MythesisProject2024/MAS_DecStream/blob/main/README.md) 区分 3.2-A 的应答方实验和 3.2-B 的完整协商。这里接入应答方的提议与拒绝动作，沿用本项目的一轮密封竞价和 FP 货币定价，未复现完整 LLM-MR-CNP。原文的多轮补充披露、提案修订、协商记忆、发起方语言生成、流处理迁移和延迟效用排序都不进入本单轮实验。

**作者实现核对**　2026-12-24 读取官方代码，以下为 Git 文件对象 SHA。

|文件|SHA|本实验采用内容|
|---|---|---|
|[README](https://github.com/MythesisProject2024/MAS_DecStream/blob/main/README.md)|625e893e0d6394203c24e0a46ecd4fab55e4fa5f|接单实验与端到端实验的边界|
|[prompting_impact.py](https://github.com/MythesisProject2024/MAS_DecStream/blob/main/adaptive_stream_agents/scenarios/prompting_impact.py)|dfcefbe3a9fa4e0cf8d23d3ea007a8c8633cea93|候选方根据请求和本地状态回答接受或拒绝。没有使用作者的标签回填模式|
|[initiator_prompting.py](https://github.com/MythesisProject2024/MAS_DecStream/blob/main/adaptive_stream_agents/scenarios/initiator_prompting.py)|8fda75669190d501f20362f3425fc09b298995c9|核对角色和请求格式。单轮只采用候选方的第一轮判断|

**调用链**　原签约方按相同规则发出外包请求，候选方先通过 V6 的型号、连续时隙、履约和经济性筛选。通过者将自己的候选时隙、待办负荷和请求摘要送给模型。模型拒绝时立即释放条件计划。模型愿意接单时，平台继续检查预留和四小时销售上限，合格者才进入名单并按原 FP 报价。因此日志中的 propose 不能直接算成已报名、已中标或已交付。既有公共订单通道独立运行 FP，模型不处理公共单。两种业务仍共享资源，承包决定会经后续队列传导到公共单。

**信息和时点**　commit 前的投标者看不到其他报价、对手排程、未来电价、实际工期和业主私有预算。历史超期率由本次候选开始时间、公开同类时长样本及返回传输时间计算。未来资源占用来自自身预留日历。过去 24 小时本地需求卡时除以容量乘 24 表示需求压力。模型请求不含订单 ID、时钟、其他用户身份和原始工作负载行。

**工程假设**　模型为本地 Qwen3.5-2B，BF16，关闭思考模式，无微调。采用英文 zero-shot 提示和双标签位置交换。将 GPU 需求、预计工期、当前空卡率、开始时 GPU/CPU 两者中更高的占用率、历史需求压力、预计交付余量及历史迟交比例转为短文本。边界见 decstream.prompts。模型按 A/B 首词元的条件概率作二选一，未生成自由文本理由。设正序 logit 差为 d1、逆序为 d2，提议分数为 sigmoid((d1−d2)/2)，严格高于 0.5 时提议。该分数未经校准。记录两个方向的原始 logits、标签总概率质量和输入文本。低标签质量与标签对调后语义不一致均需谨慎解释。完全相同的两个提示可复用确定性模型计算，不复用历史成交或真实标签。模型不可用时直接报错。

**实验对照**　与相同窗口、相同 GPU 排列和种子的 FP 进行配对，评估 B2B 选择性接单引起的变化。三类改变需要区分。模型在共同筛选后主动拒绝、平台在模型提议后阻止成交、其他订单因队列变化触发不同筛选。不能由总利润变化直接推出报价策略改善。

## 运行核对

在项目根目录分两个终端启动，给两个进程设置相同且未使用的本地 socket。示例使用本地模型和 CPU。请先设置实际模型目录。

```bash
export QWEN_MODEL=/path/to/Qwen3.5-2B
export DECSTREAM_SOCKET=/tmp/arena-mas-local-test.sock
QWEN_DEVICE=cpu python coupled/arena_v6/paper_adaptations/decstream_backend.py
```

```bash
source coupled/arena_v6/paper_adaptations/env.sh
export DECSTREAM_SOCKET=/tmp/arena-mas-local-test.sock
DECSTREAM_TRACE_TEST=1 "$PY" -m unittest "$RUN.test_decstream" -v
"$PY" -m "$RUN.runner" decstream --workers 8
"$PY" -m "$RUN.decstream" "$PAPER/results/decstream"
```

第一终端打印 ready 之后，再运行第二终端。完成后在第一终端按 Ctrl+C，服务会移除自己创建的 socket。离线校核核对原文提示、双向输出、被动驳回、提交与成交记录。汇总表 responder_audit.csv 中的 disagree 表示同一请求交换选项后两次独立硬判断不一致，wins 表示中标，不代表后续履约成功。

### CPU 小样

种子 101，首个均衡容量排列，用原 runner.run_path 重新分配截短窗口中的公开与本地订单。非完整配对实验。两次回放的逐条输入和输出相同，均通过原市场校验及新增的接单链路校验。

|轨迹|到达数|模型判断|愿意参与|平台再拦截|正式报价|中标|标签顺序改变单向判断|
|---|---:|---:|---:|---:|---:|---:|---:|
|Kestrel W1 前 27 小时|273|15|10|4|6|3|0|
|Alibaba W1 前 24 小时|38|3|1|0|1|1|2|

Kestrel 小样延长至 27 小时以覆盖窗口中较晚出现的本地外包询价。初始 CPU 测试以等号连接选项，简单算术示例的两个选项分数相近，服务按自检规则拒绝启动。随后使用之前 Qwen 实验的带括号选项格式和双向合并自检，才开始工作量测试。CPU 逐单记录保留在本地存档。模型首词元分数对提示格式敏感，硬判断可能随数值精度或硬件变化。
