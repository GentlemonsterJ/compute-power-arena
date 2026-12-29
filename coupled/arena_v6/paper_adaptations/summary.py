"""Generate readable paired result tables and training plots from audited files."""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
from .report import LABELS
HERE=Path(__file__).resolve().parent
ARMS=['park','ewa','fp','mahrl','dron','nfsp','decstream']
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE/'results')
    root=p.parse_args().root
    out=root/'summary'
    d=pd.read_csv(out/'market_summary.csv').set_index(['window','arm'])
    delta=pd.read_csv(out/'market_paired.csv').set_index(['window','arm','metric'])
    train=pd.read_csv(root/'checks/learning_curve.csv')
    lines=['# 现有四中心市场的三篇论文方法适配结果','',
           '主表汇总两个测试周。先对各周同一种子的均衡容量排列取均值，再对两周等权，最后计算 5 个种子的均值和样本标准差。经营利润为每中心每周 AUD。成本为每按时交付 GPU·h 的电费与外部传输费。覆盖、利用、越限、竞争及成交均为百分比。竞争与成交的分母为公共邀请，竞争要求至少两家有效报价。','',
           'FP 是共同参照。MAHRL 调整开工时段、报名和连续报价，DRON 和 NFSP 只变更公共报价，MAS-DecStream 只改变本地委托的应答。Park 与 EWA 为旧版双渠道策略。不同决策权限不能直接作为相同动作空间下的算法排名。','']
    for scope in ['Kestrel','Alibaba','Kestrel W1','Kestrel W2','Alibaba W1','Alibaba W2']:
        lines.extend(['## '+scope,'','| 方法 | 利润 ↑ | 成本 ↓ | 按时卡时覆盖 ↑ | GPU 利用 | 峰值 MW ↓ | 计划越限 ↓ | 多方竞争 | 公共成交 |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for arm in ARMS:
            r=d.loc[scope,arm]
            lines.append(f'| {LABELS[arm]} | {r.profit:,.2f} ± {r.profit_sd:.2f} | {r.delivery_cost:.4f} | {r.coverage:.2f} | {r.gpu_util:.2f} | {r.peak:.4f} | {r.planned_overload:.2f} | {r.public_multi_rate:.2f} | {r.public_signed_rate:.2f} |')
        lines+=['','| 策略减 FP | 经营利润差及 95% 区间 AUD | 覆盖率差及 95% 区间，百分点 | 四家合计罚金差 AUD | 四家合计代工成交笔数差 |','|---|---:|---:|---:|---:|']
        for arm in ARMS[3:]:
            def interval(k):
                a=delta.loc[scope,arm,k]
                return f"{a['mean']:+.2f} [{a.lo:+.2f}, {a.hi:+.2f}]"
            lines.append(f"| {LABELS[arm]} | {interval('profit')} | {interval('coverage')} | {delta.loc[scope,arm,'fines']['mean']:+.2f} | {delta.loc[scope,arm,'trades']['mean']:+.2f} |")
        lines+=['']
    lines+=['## 如何解读','','配对区间采用自由度 4 的双侧 t 区间，只反映这两周上五个种子引入的波动。多个比较没有做显著性校正。训练种子和回放种子共同变化。各周单列以避免隐藏时间差异。','',
            'RL 的 10 个训练回合只重复组合历史订单，未验证收敛。训练和验证压力不同，训练图内的直接收益是该回合四个中心的平均公共订单贡献，未扣空载电费。验证不参与选优，实际测试使用第 10 回合权重。','',
            '逐轮图按公共询价轮次累计最终订单贡献。它与整个中心的经营利润采用不同口径。MAS-DecStream 的直接动作发生在本地委托通道。任何公共订单差异都来自队列和资源传导。','']
    (out/'RESULTS.md').write_text('\n'.join(lines))
    plt.rcParams.update({'font.family':'STIXGeneral','font.size':13,'axes.spines.top':False,'axes.spines.right':False})
    for ds in ('kestrel','alibaba'):
        fig,ax=plt.subplots(figsize=(7.3,4.35),layout='constrained')
        for k,c,m,ls in zip(ARMS[3:6],['#266EAF','#D95D14','#128276'],'os^',['-','--','-.']):
            r=train[(train.dataset==ds)&(train.arm==k)&(train.window=='train')]
            ax.plot(r.episode,r.public_margin,label=LABELS[k].split(' (')[0],marker=m,ls=ls,
                    color=c,mfc='white',mew=1.5,ms=6,lw=2)
        ax.set_title(ds.capitalize()+'  ·  Historical training',fontweight='bold')
        ax.grid(axis='y',color='#dcdfe1');ax.set_axisbelow(True)
        ax.legend(ncol=3,loc='best',fontsize=10,frameon=False)
        ax.set_xticks(range(1,11));ax.set_xlabel('Training episode')
        ax.set_ylabel('Public margin per DC (AUD)')
        fig.savefig(out/f'{ds}_training.png',dpi=240)
        plt.close(fig)
if __name__=='__main__':main()
