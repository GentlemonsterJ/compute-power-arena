# Liu 等，2026 年。算力报价模块的可复核范围

[期刊摘要](https://ieeexplore.ieee.org/abstract/document/11644592)与[香港科技大学论文记录](https://researchportal.hkust.edu.hk/en/publications/opponent-modeling-based-dynamic-resource-trading-for-multi-uav-as/)确认，研究对象为多无人机辅助边缘计算中的长期服务定价、飞行轨迹与移动用户卸载决策。作者给出了 DRON-D3QN 和 NFSP-D3QN 两条技术路线。目前未获得可核对的算法全文、超参数表或作者实现。请将结果标注为 **DRON-D3QN (Inspired)** 和 **NFSP-D3QN (Inspired)**。两者是同一篇论文的两个方法。

## 可追溯的算法组件

- [He 等，ICML 2016](https://proceedings.mlr.press/v48/he16.html)讨论了 DRON-concat。这里在 `opponent.Dueling.forward` 中单独编码本地信息与三名对手的可见特征，再拼接估计动作价值。只使用时序差分损失，无需以未公开落标价作标签。
- [Heinrich 与 Silver，2016](https://arxiv.org/pdf/1603.01121)的 NFSP 使用强化学习和监督学习两种记忆。这里 `Opponent._record` 将所有经历写入先进先出回放池，只用最佳响应分支产生的状态、可行集合和动作更新蓄水池。监督网络在可行集合内用交叉熵学习平均策略。训练时每次独立询价抽取分支，区别于原始扑克场景按整局抽取。评测只采样冻结的平均策略。
- [Wang 等，2016](https://arxiv.org/abs/1511.06581)的价值与优势网络用于两个方法的最佳响应。合并公式为 `Q = V + A − mean(A)`。按[Double DQN](https://arxiv.org/abs/1509.06461)在下个可行集合内用在线网络选动作，用延迟目标网络估值。终态目标仅为当轮实际回报。

## 本市场中的工程选择

四家中心分别实例化，分开保存参数、经验池和随机数流。中心位置固定，资源日历及资格检查由共同市场提供。价格动作索引仅在传入合法集合中选择。无价格可选的订单先由市场拒绝。终局训练从已结算的本地经历构造转移，按决策顺序串联。无法将一个新报价直接解释为针对对手当前私有报价的响应。

默认参数保存在 `opponent.Settings`，同时写入推理权重文件。DRON 单独将本地和对手信息编码为 32、16 维，NFSP 则将全部输入联合编码为 48 维。两者后续使用 32 维隐层。NFSP 平均策略网络的隐层宽度为 48 和 32。网络采用 ReLU。每个最佳响应学习器使用 Adam，学习率 0.001，折扣 0.95，Smooth L1 损失，梯度范数上限 5。每批回放至多 64 个样本，每次学习按新增决策数除以 8 向上取整确定更新步数，每 40 步硬同步目标网络。回放池上限 8192，NFSP 蓄水池上限 4096，最佳响应分支概率 0.25。训练时最佳响应的随机探索率在前 2500 次报价决策中从 0.30 线性下降至 0.05。DRON 正式评测固定选择价值最大的合法报价。所有参数均属于本次实现假设，未按测试利润选择。保存文件用于推理，未保存优化器、回放池及断点续训状态。

## 数值验证

从项目根目录运行以下命令。依赖 NumPy 和 PyTorch，可在 CPU 执行。

```bash
cd coupled
PYTHONPATH=benchmark_v2:. OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" python -m unittest -v arena_v6.paper_adaptations.test_opponent
```

单元测试检查在线和目标网络不一致时的数值解、终态屏蔽、非法动作、对手编码器实际更新、最佳响应样本与平均策略样本分离、随机数隔离和推理权重恢复。测试用人工奖励不属于真实轨迹实验结果。
