# 方法来源与复核范围

## Kokkinakis 等，CCGrid 2026

[论文 DOI](https://doi.org/10.1109/CCGrid68966.2026.00068) · [作者仓库](https://github.com/kokkinakis115/MHARL_Application_Placement) · [分层模型](https://github.com/kokkinakis115/MHARL_Application_Placement/blob/master/model/mahrl.py)

2026-12-24 从作者默认分支提取 9 个文件，按路径核对 Git 文件对象 ID。仅保存所需的模型与算法核对材料，整个作者实验平台及其检查点不在此目录。发布版不附原始文件。使用 MAHRL 前，按[依赖说明](../../../../docs/METHODS.md)从授权的本地检出中校验和安装 actor.py 与 critic.py。未拿到可逐式核对的期刊或会议全文，方法依据以作者开源实现为主。

| 路径 | Git blob |
|---|---|
| README.md | bfe52549aff12d6b3501b31dfd41f95a68b2a4a8 |
| model/actor.py | c71313a4d00aeb411f4f66b1bb566dda34f7196a |
| model/critic.py | 68cc72055e7d49e5ed5d2aef4a06d48fa9fdf4ca |
| model/mahrl.py | b3c33166eee351c5f1c5820ff11fde82c566f33e |
| envs/env.py | 57f6019bcec661e9cb85c0fac6d87d9b1a03c025 |
| train.py | 7b03ffbadc26efe8ade6844e9b87db135179df4f |
| test.py | ada8ac20c4f2daa03d2a80acabcab1ca3aec82d9 |
| trainer/runner.py | 600d67b35ba72a9ef9e5c8a9f48944888e814606 |
| utils.py | f5265a018edbac390a7fe1ff7e8413822d2c0627 |

| 作者实现 | 本次接入 |
|---|---|
| SelectionNet / SelectionValueNet | 资源类型改为本机可行 GPU 起始时间和放弃，掩去重复时隙。4 头注意力保留，按中心关掉通信，单中心独立参数。 |
| PriceNet / PriceQNet | 连续单价映射到 0.10 至 1.50 AUD/约定卡时，向上对齐平台 0.0001 的精度。四中心不共享真实负载，价值网络只见自己的选项。 |
| ClipPPOLoss、GAE、DDPGLoss、TD0 及 soft update | mahrl.py 用 PyTorch 对等实现更新步骤，未使用原 TorchRL 环境。上层 256 和下层 128 隐藏维缩到 64，两个价值网络 64。网络互不共享，部分初始化、噪声、学习率与训练预算采用工程值。 |
| 资源发起方效用、承接方价格减成本及其他奖励 | 只训练公共订单承接方。放弃、被额度拦截、落标回报均为 0，中标回报为客户成交额减 SLA 罚金与增量电费。未加入原环境效用或流标罚项。 |
| 谷歌工作负载统计驱动的联邦资源租赁 | 换成 D 组半合成订单、平台密封反向一价拍卖、15 分钟同网结算。固定本地执行和委托规则，不主张复现原文效用。 |

## 另两篇

[Liu 等的可核实部分](liu.md)和 [MAS-DecStream 的原文与作者实现对应关系](mas.md)单列。DRON、NFSP 只按公开机制重建。MAS-DecStream 只迁移应答方，使用本地真实 Qwen3.5-2B，货币报价仍取 FP。
