"""Build reviewable Markdown and numeric Excel files from the scored records."""
import json, math,re
from pathlib import Path
import numpy as np
import pandas as pd
from stats import ROOT,LAND,MAIN,STEPS
from openpyxl import load_workbook

plans=[
('V1','Comparable','协议与时间窗口','旧首段 168/336 h，清尾 48 h','历史库、24 h 状态、48 h 接单、72 h 清尾','审核冷启动与存量任务'),
('V2','B','预测与预留','全局 P85，少于 32 条为 1 h，最高 24 h','K 近邻均值，A 保留 P85，B 重新生成旧式合同','A 组逐单冻结原合同与计费'),
('V3','Full','合同与生命周期','e 同时定价、排程和交期，硬限后继续','分离估计、独立计费、预留、交期，硬限终止','另测固定收入、固定交期和继续执行'),
('V4','Open','本地无时隙的询价权限','必须有回退时隙','有限回退、缺时隙可询价、释放后补排，主组仍限一次','另测重询、费用、迁移率、容量'),
('V5','F','设备与业务异质性','原 B75 机房与归属','卡数权重 34/27/23/16%，组合能效、订单、链路差异','同质及单因素、中心轮换'),
('V6','D','供电模型','IEEE 30 原网','共享馈线与边际调峰，紧张档 r=0.60','原网、固定、复制、容量、背景和规则对照')]
T1=pd.DataFrame(plans,columns=['阶段','主组','改变因素','参照','采用设置','独立检验'])
def read(f):return pd.read_csv(ROOT/f)
def stack(name):return pd.concat([read(f'{v}/{name}.csv') for v in STEPS],ignore_index=True)
def term(x,d=2):
    if pd.isna(x):return 'NA'
    if isinstance(x,(float,np.floating)):return ('%.*f'%(d,x))
    return str(x).replace('|','/').replace('\n',' ')
def table(tab,d=2):
    def line(xs):return '| '+' | '.join(term(x,d) for x in xs)+' |'
    return '\n'.join([line(tab.columns),line(['---']*len(tab.columns))]+[line(row) for row in tab.itertuples(index=False,name=None)])
def sub(data,cols,labels):
    c=cols.split()
    assert len(c)==len(labels.split()),(c,labels)
    b=data[c].copy()
    if 'dataset' in b:b.dataset=b.dataset.replace({'alibaba':'Alibaba','kestrel':'Kestrel'})
    b.columns=labels.split()
    return b
def key(t):return t.sort_values(['dataset','tag'],ascending=[False,True])
def joined(a):return '\n\n'.join(a)+'\n'
def out(path,items):path.write_text(joined(items),encoding='utf8')
main=key(read('summary/main.csv'))
allarms=key(read('summary/all_variants.csv'))
sds=key(stack('all_sd'))
win=key(read('summary/windows.csv'))
centers=key(read('summary/dc_mean.csv')).sort_values(['dataset','tag','dc'],ascending=[False,True,True])
feedback=key(read('V6/feedback/means.csv'))
response=read('V6/response/aggregate.csv')
original=read('V1/original_mean.csv')
pairs=pd.read_parquet(LAND/'paired.parquet')
wanted=list(zip(MAIN[1:],MAIN[:-1]))+[(MAIN[-1],MAIN[0])]
def selectpairs(a,ls):
    return a[pd.MultiIndex.from_frame(a[['arm','reference']]).isin(ls)]
paired=selectpairs(pairs,wanted)
metrics='ontime_work_pct ontime_pct sla_penalty trade_deal_n trade_competitive_pct profit profit_per_ref utilization zero_work_pct'.split()
def stats_frame(t,var):
    s=sds.set_index(['dataset','tag'])
    b=t.copy()
    for m in var:
        b[m]=[f'{term(v)} ± {term(s.loc[(ds,tag),m])}' for ds,tag,v in zip(t.dataset,t.tag,t[m])]
    return b
def interval(q,metriclist):
    r=q[(q.offset==-1)&q.metric.isin(metriclist)].copy()
    r['interval']=[f'{x.delta:+.2f} [{x.low:+.2f}, {x.high:+.2f}]' for x in r.itertuples()]
    return r.pivot(index=['dataset','arm','reference'],columns='metric',values='interval').reset_index()
def conditions(t):
    return sub(t,'dataset tag mae rmse ratio under_pct over_pct zero_pct zero_work_pct zero_hard_pct','数据 方案 MAE_h RMSE_h 预计/实际 预留不足% 过量% 零等按时% 零等覆盖% 零等硬限失败%')
def serving(t):
    return sub(t,'dataset tag active_utilization utilization ontime_pct ontime_work_pct unstarted_n sla_penalty post_pct','数据 方案 接单期利用% 全窗利用% 按时单% 按时卡时% 未启动单 罚金AUD 终止后实占%')
def trading(t):
    return sub(t,'dataset tag trade_call_pct trade_registration_pct trade_bid_pct trade_multi_pct trade_competitive_pct trade_deal_n trade_deal_pct trade_success_given_deal_pct','数据 方案 询价% 报名% 报价% 多报价% 经济竞争% 成交单 成交% 成交后交付%')
def finances(t):
    return sub(t,'dataset tag dc customer sold bought electricity transfer auction fines profit lifecycle_profit','数据 方案 中心 客户收入 卖出收入 买入支付 电费 传输 询价 罚金 窗口利润 生命周期利润')
def power(t):
    return sub(t,'dataset tag energy peak dc_peak dc_share_pct price_delta line_pct line_max_pct feeder_pct','数据 方案 电量MWh 系统峰MW 四站峰MW 耗电占比% 价差绝对均值 达限% 最高线载% 主干调峰%')
def action(t):
    return sub(t,'tag dataset panel intervention n bid_change_events bid_change_conditional_events bid_change_conditional_n schedule_change_events strict_schedule_events strict_n','方案 数据 角色 干预 组合数 投标动作变化 持续投标变价 持续报价分母 时段反转 严格时段反转 严格分母')
def ablate(t):
    return sub(t,'dataset tag sla_n sla_h sla_penalty unstarted_n utilization ontime_work_pct profit life_profit','数据 诊断 违约单 违约卡时 罚金AUD 未启动单 利用率% 按时卡时% 平均利润 生命周期利润')
def finance_avg(t):
    return sub(t,'dataset tag customer electricity total_profit profit life_profit profit_per_ref profit_margin_pct unit_delivery_cost','数据 方案 合同收入 电费 四站合计利润 平均利润 生命周期均利 每参考卡时利润 利润率% 单位交付成本')
def simple(t):
    return sub(t,'dataset tag mae zero_work_pct ontime_pct ontime_work_pct trade_call_n trade_deal_n trade_competitive_pct sla_penalty profit','数据 方案 MAE_h 零等覆盖% 按时单% 按时卡时% 询价单 成交单 竞争% 罚金 平均利润')
T2=conditions(main)
T3=serving(main)
T4=trading(main)
T5=finances(centers)
T6=power(main)
T7=action(response.query("tag in ('V6_B','V6_D')"))
orig=read('Diagnostic/original_seed_mean.csv')
test=read('Diagnostic/test_seed_mean.csv')
T8=ablate(orig)
fb=sub(feedback,'tag dataset offset direct_ask direct_registration direct_bid_price full_bid_price full_ask full_outsourcing start_changed mean_abs_price','开关组 数据 起点 单步询价% 单步报名% 单步单价% 全程单价% 全程询价% 全程外包% 全程开工% 均绝对价差')
wtable=sub(win,'dataset tag offset jobs reference_h active_utilization ontime_pct ontime_work_pct trade_competitive_n feeder_pct profit','数据 方案 起点 单数 参考卡时 接单期利用% 按时单% 按时卡时% 竞争单 调峰% 平均利润')
extra=[
'旧窗口 10 次独立重跑及新窗口 20 次独立参考回放通过逐单一致性检查，见 Diagnostic/replay_check.csv。旧首段与后移的窗口不能作一对一因果对照。V1_History 为无队列的历史预热。时长与价格都从冷态开始的对照见 V2_Cold 和 Diagnostic/Cold，后者单独冻结合同。',
'预测选择、全字段核对、前 1、6、24、48 h 和长任务五档见 [时长审计](PREDICTION.md)。K 的 V2_B 预留不足由 5.18% 升至 34.39%。仅用 MAE 选排程时长会低估尾部风险。验证评分另计校准、总量和时段稳定性。没有按利润重选。V2_Cold、Prior、Condition、V1_History 都没有系统预热，对应冷态、先验、条件历史及全局历史。V2_CondState 另带队列。',
'固定交期仅改计费的 Price，K/A 按时卡时为 39.80%/10.11%。固定收入和外包计费的 FixedIncome 为 36.79%/7.72%。两者均按 Continue，比较 V2_B。SameIncome 与 Full 的合同总额分别为 K 2656.37/2766.23、A 1314.35/807.35 AUD。保持每单收入后，A 利润增至 146.96，覆盖仍只有 8.06%。已重新检查固定窗口，不含超过 72 h 清尾的额外占用。',
'迁移率 40%、65%、80%、100% 下 K 的平均成交为 6.3、9.9、11.4、13.2 单，A 为 10.6、14.4、17.7、17.3。故开放资格不保证成交单调增长。资源负载目标 50%、75%、90% 下 K 为 1.5、9.9、17.0，A 为 27.1、14.4、14.8。V4_Cross 同时设置可迁移 100%、目标 90% 及传输费一半，作为压力组合。准入、报价与流标分解见 [交易审计](../trade.md)。',
'仅重配服务等级的 E 相对 A，成交 K 从 2.3 到 5.2、A 从 8.3 到 10.1。完整属性轮换四个位置时 K 平均中心利润在 504.58–504.59 AUD，A 在 100.41–103.69 AUD。原网节点价差极弱，轮换仍可能受整数抽签、种子与位置影响。详见 trade_flows_mean.csv、centers_mean.csv。',
'效率与经营激励分别分析。开关 D 相对 Doff，每中心平均利润的五种子配对 95% 区间 K 为 [−9.37, −7.55] AUD，A 为 [−11.66, −4.07] AUD。改变网络与只开关价格采用两个对照。平均电价反馈与单一对手能够改变最优报价是两项不同的检验。']
def reports():
    for i,v in enumerate(STEPS):
        h=ROOT/v
        txt=[f'# {v}　{plans[i][2]}',table(T1.iloc[[i]]),
             (h/('复核.md' if i==0 else '阶段检查.md')).read_text().replace('# V1 复核与新时间协议','## 审计').strip(),
             extra[i],
             '## 本阶段全部方案',
             'Kestrel 和 Alibaba 分别使用四个时窗起点中的两个。按时卡时、经济竞争、平均中心利润均为均值 ± 五个种子的样本标准差。金额为 AUD，罚金是四站总计。其他指标的均值和标准差可在同目录 all_mean.csv 与 all_sd.csv 查到。',
             table(simple(stats_frame(allarms[allarms.tag.str.startswith(v+'_')],['ontime_work_pct','trade_competitive_pct','profit'])))]
        ps=pairs[pairs.arm.str.startswith(v+'_')]
        z=interval(ps,['ontime_work_pct','profit','trade_deal_n'])
        txt+=['## 配对差及 95% 区间',
             '方案减参照。按时卡时差单位为百分点，利润差单位为每中心 AUD。每窗分别结果见 paired.csv，按指标完整结果见 paired.parquet，中心差值见 paired_center.parquet。',
             table(sub(z,'dataset arm reference ontime_work_pct trade_deal_n profit','数据 方案 参照 按时卡时差 成交单差 平均利润差')),
             '## 主组按时窗拆分',table(wtable[wtable['方案']==MAIN[i]]),
             '## 边界与执行',
             '同一时窗使用原始提交顺序、参考时长、外部电力市场和 101–105 五个种子。除明确试验的参数外，继承上一主组。预测与合同假设、服务等级、站点身份与馈线均属仿真设定。原始 GPU 需求与时间来自筛选后的作业数据。主组的同一自适应策略与一价结算保持固定。V6 另有明确命名的简单策略对照。',
             f'[变体配置](config.json) · [逐种子结果](runs.csv) · [统计定义](../METRICS.md) · [命令与依赖](../README.md)\\n\\n依次完成前序阶段，再从 arena_stages 运行 `source env.sh`、`python evolve.py {v}`、`python check.py {v}`、`python score.py {v}`。全部阶段后用 `python stats.py` 与 [重建脚本](../reproduce.sh) 最后几步生成报告。'.replace('\\n','\n')]
        out(h/'REPORT.md',txt)


def summary():
    ci=interval(paired,['ontime_work_pct','profit','trade_deal_n','trade_competitive_pct'])
    p=read('summary/infeasible_mean.csv')
    r=read('summary/strata_pooled.csv').query("tag=='V6_D'")
    m=read('summary/margin.csv').query("tag=='V6_D' and threshold>=0.01")
    f=read('summary/electricity_ci.csv').query("ref=='V6_Local'")
    diag=read('Diagnostic/original_paired.csv')
    diag=diag[(diag.offset==-1) & ((diag.reference=='Reference')&~diag.arm.isin(['Perfect','EDF']) | (diag.reference=='Local'))]
    dg=diag.pivot(index=['dataset','arm','reference'],columns='metric',values='delta').reset_index()
    out(LAND/'REPORT.md',[
    '# 四中心算电耦合仿真 V1–V6 实验复核',
    '**共享馈线让电价能改变排程和部分投标决策。长任务合同仍有严重缺陷，且大多数订单没有进入有效竞争。** 当前适合验证机制，暂不宜把全订单利润用作判断 Agent 优劣的唯一依据。',
    '共 67 种环境与对照配置、两套轨迹各两个互不重叠的测试段、每段五个配对种子，共 1,340 次主矩阵运行。另有 340 次独立回放和违约诊断，以及逐单干预与 29 条对手变化分支。所有主组沿用历史统计预测、贝叶斯更新、反事实推演和密封反向一价。没有接入 LLM 或训练模型。额外成本与固定加价两组仅检验环境。V1 存档保持原样。',
    '## 先看三个结果',
    '1. **为何大量卡时迟交**　原窗口把所有任务改成立即启动，仍有 5,369.03 和 6,318.10 GPU·h 无法按时交付。分别占原违约卡时 53.34% 和 95.48%。但这些订单在实际回放只贡献总罚金的 14.10% 和 13.71%。交付率低和罚金高主要涉及不同订单。',
    '2. **哪里形成竞争**　V6_D 中至少两家有效报价的订单为 Kestrel 1.72%、Alibaba 2.13%。若要求同一卖方能切换承接者、可胜且有超过 0.10 AUD 的预估毛利，并被对手压低超过 0.10 AUD，比例为 0.94% 和 1.58%。提高到 1 AUD 后均为零。',
    '3. **哪里形成电力博弈**　原网开关反馈，在两套测试段均未改变任务决策。切换至受限馈线后，改变一名对手的可调任务开工时点，目标方最低增量成本时段分别在 41/1,050 和 43/463 个组合中改变。约束可以影响时段，尚未发现这类对手干预会让持续投标的目标方更改单价。',
    '## 样本、复核和实验边界',
    'Kestrel 只含已完成作业，30,004 条中选 9,868 条 H100 单卡单节点。Alibaba 的 466,867 条中选 14,514 条 A100 Spot 单卡单实例。后者的 [字段说明](https://github.com/alibaba/clusterdata/blob/master/cluster-trace-v2026-spot-gpu/README.md) 和 [作者模拟器](https://github.com/Sjtucitlab/Spot/blob/e998d5453e626a0b743b3fd5137c54c987db780b/utils.py#L46-L68) 支持把 duration 用作参考需求，无法确认原作业连续不可抢占。两种 GPU 分开仿真。签约归属、价格、服务等级、交期、机房、馈线均为构造值。NSW1 仅提供历史电价与背景形状，和任务数据不构成同一真实市场。',
    '旧窗口为 Kestrel 前 168 h、Alibaba 前 336 h，各另加 48 h 清尾。下表来自原逐单日志。另从订单到达开始独立重跑 10 组，逐单核对 ID、归属、执行方、参考和预测时长、开工、实占、收入、罚金和交易款。新协议也做了 20 次一致性回放。[检查记录](../Diagnostic/replay_check.csv) 可复核。',
    table(sub(original,'dataset n est ref zero_upper coverage post_pct no_slot multi_pct dc_peak peak feedback','数据 订单 预计卡时 实际卡时 零等上界% 实际覆盖% 终止后占用% 无时隙单 多报价% 站峰MW 系统峰MW 反馈均幅'),5),
    'Kestrel 从首笔起至第 240 秒含端点有 246 单，第 241 秒为 252 单，其中 126 单超过 17 小时。冷态少于 32 份历史时仅给 1 h 并受申报上限约束。前 24 h 很难看到同批长任务标签。原窗口对停机后占用使用总实占加权百分比。新窗口按每段每种子比例等权。',
    '新协议在 Kestrel 第 288、552 h 和 Alibaba 第 1320、2160 h 各接收 48 h 订单，另做 24 h 真实队列预热和 72 h 无新单清尾。共 1,205 和 613 个不同测试订单。每段状态预热从相同 V1 机制开始，容量和物理条件变更按对应组生效。独立历史库只发布提交加参考时长再过 24 h 的样本，价格只看过去。订单账本归新单并承担全期空载，存量真实占用进入利用率和电价。详见 [口径](../METRICS.md)。',
    '表内默认每个种子先在两个窗口等权平均，再跨 101–105 汇总，± 为样本标准差。差值用同窗同种子相减，95% 区间基于五个种子，不能推及其他真实时间段。各窗差异另列。多项探索性对照未校正多重比较。金额用 AUD，合同收入和罚金按四站合计，平均利润按单中心。NA 表示不适用或无分母。',
    '## 表一　预设的累计修改',table(T1),
    'V1 到 V6 主标签为 V1_Comparable、V2_B、V3_Full、V4_Open、V5_F、V6_D。V6_D 是受限馈线实验条件，未按照利润筛选。所有变体、配置和独立结论分别见 '+'、'.join(f'[{v}](../{v}/REPORT.md)' for v in STEPS)+'。',
    '## 表二　预测与合同能否履行',table(T2),
    '只比较在验证期已发布的历史结果。Kestrel 验证区间 [96,192) 在第 264 h 截止选型，Alibaba [336,1080) 在第 1296 h 截止。K 选基于 CPU、申报时限、QoS 和时刻的 64 近邻均值。A 仍选全局 P85，所以 A 的 V2 主组与 V1 一致。K 的 MAE 由 7.59 降至 4.32 h，预留不足率却从 5.18% 升至 34.39%。第一测试窗有 38 笔 24–72 h 作业，实际 1,479.53 卡时只预计 474.84。全窗总量接近也可掩盖此类错误。[验证折、冷启动及分位数](../V2/PREDICTION.md) 单独给出。',
    'V2_A 冻结 V1 合同，K 覆盖由 49.91% 降到 46.58%。V2_B 重新生成合同后降至 39.09%。原估计同时给大量短单更高收入、更长交期和更大预留。V3 计费时长改为条件 P50 与 P85 中点，向上取 0.25 h，预留取估计与 P85 的较大者。交期为到达加计费时长再加允许等待。以下为合成等级，基价 1 AUD/卡时。迟交按线性比例，硬限未交只扣终止罚金且不再付承接款。',
    table(pd.DataFrame([['紧急',20,1.5,1,8,1.2,1.6],['常规',50,1,4,24,1,1.25],['弹性',30,.7,12,36,.6,.85]],columns='等级 比例% 价格倍数 等待h 宽限h 迟交罚金上限/收入 终止罚金/收入'.split())),
    '## 表三　利用率和 SLA 表现',table(serving(stats_frame(main,['ontime_pct','ontime_work_pct','sla_penalty']))),
    '硬限继续运行改为硬限终止，K/A 在统一窗口消除 103.88/332.05 卡时的无收入占用，覆盖仅从 35.68/7.89% 变为 35.69/8.39%。表中利用率包含空闲清尾，只有接单期列衡量前 48 h。75% 是整条轨迹的装机校准目标。长期作业保留在分母中。',
    '下表仅 V6_D，将两个窗口的同类订单和工作量合并后求比率，按时率和覆盖率可与等窗口主表不同。时长层与服务层分别覆盖全样本，不应跨层相加。',
    table(sub(r,'dataset label jobs work_share_pct zero_work_pct ontime_pct ontime_work_pct sla_penalty','数据 子集 订单 卡时占比% 零等覆盖% 按时单% 实际覆盖% 罚金')),
    'K 有 48 笔、A 有 24 笔超过 24 h，分别占两窗合并参考卡时约 46.35% 和 46.03%，无一按时交付。K 两窗没有超过 72 h 的订单。A 至多 1 h 的短单仅占参考卡时 4.40%，却贡献 300.02 AUD 罚金。两类问题需要分别处理。',
    '## 表四　从询价到履约',table(T4),
    '询价、报名、报价、多报价、竞争、成交均以全部到达订单为分母，交付列以成交订单为分母。多报价是漏斗的另一个分支，单家也能成交。V4 开放无时隙询价对 V3 的成交均值变化为 K +1.1 单、A +3.7 单，区间分别为 [−0.88,+3.08]、[−0.09,+7.49]，尚不稳定。A 平均询价从 52.7 增至 111.5，未启动从 56.9 降至 49.5，覆盖反降 0.26 个百分点。V6_D 仍有 47.61% 和 75.48% 的询价单从未有人报名。',
    '同轮多报价后，固定真实抽签结果对应的随机键、其他卖方报价和计划时段。扫描原候选价表，在同一卖方可以引起承接者切换的条件下，要求可得毛利和竞争压价额都超过指定 AUD 门槛。仅离线读取封存报价。[逐单定义](../trade.md) 及 [逐种子结果](margin_by_seed.csv) 可复核。',
    table(sub(m,'dataset threshold competitive_n orders_pct work_pct','数据 门槛AUD 单数 订单占比% 参考卡时占比%'),3),
    '## 表五　每家中心的经营结果',
    '各版本分中心的完整分解见 Excel 表五和 [中心均值](dc_mean.csv)、[标准差](dc_sd.csv)。下列先给 V6_D 账本，再给所有版本归一化结果。客户签约方承担违约与传输成本，执行方承担实际电费。内部付款抵消。终止后客户收入仍按原合同记账并扣罚，不代表真实退款合同。',
    table(finances(centers.query('tag=="V6_D"'))),table(finance_avg(main),3),
    '旧估计曾抬高 Kestrel 的计费卡时。V1 到 V2_B 每窗四站合同收入从 5,034.08 降到 2,656.37 AUD。不能用此利润下降评价同一个 Agent 的能力。V3_SameIncome 逐单锁定 V2_B 收入，K/A 平均利润 493.57/146.96，覆盖为 36.62%/8.06%。用验证期均价做归一控制的 V3_Norm 无法消除后续分布漂移。各组无生命周期价格缺口，主矩阵有些窗口末仍有已终止作业占卡，另按无新增订单实际续算余电费。',
    '## 表六　供电、价格与拥塞',table(T6,5),
    '主干调峰率与全部线路达限率分别统计，均非非法越限。供电价格 = NSW1 历史基价 + 同背景下有负荷和无负荷两次 DC-OPF 的 LMP 差。纯 LMP 与固定价另分组。共享支网从原 8 号母线移动一部分背景负荷，避免重复计量，四站原接入点改接同一主干的四条支线。紧张档额定 K 0.098713 MW、A 0.014769 MW，按设备满载与空载定标，使用 195.75 AUD/MWh 的合成本地调峰补足差额。支线未受限时四家面临相同节点价格，中心间价差可以接近零。',
    '宽松、中等、紧张、高压四档主干调峰率 K 为 0、0、2.67%、21.83%，A 为 0、2.25%、21.58%、45.08%。未调用应急电源，实占与功率平衡检查均通过。同步放大 32 份后 K 和 A 共 3,424 和 800 卡，系统仍未出现原线路达限。复制只改变代表规模，不增加独立样本。参数、机组、线路、各站功率和六组压力检验见 [电网审计](../V6/physics.md)。',
    '### 算力交易怎样改变供电',
    '下表是共享支网允许交易减只在本地执行，比较 120 h 实际供电。功率与电价取同小时绝对差，其余指标按字段定义。它包含执行方、排程和后续市场相互影响。每中心价格的绝对差单位为 AUD/MWh，均值区间是五对种子的 t 区间，非负指标下界可能小于零。',
    table(sub(f[f.metric.isin(['assigned_changed_pct','start_changed_pct','avg_site_price_abs','binding_changed_pct','mean_abs_total_kw'])],'dataset metric value sd low high','数据 指标 均值 标准差 区间下界 区间上界'),4),
    '### 供电怎样改变算力交易',
    'B、C、D 各自与相同物理网关闭反馈的组配对。单步固定真实反馈轨迹的决策前状态，另用固定价重做该笔决策。全程分别从订单到达开始回放。单价分母仅双方都出价的订单和投标方，报名分母为双方都询价的潜在承接方，开工分母为全部订单。不能以全程减单步直接得到排队的纯因果效应。',
    table(fb,3),
    'D 相对 Doff，每中心电费 K/A 增加 6.42/7.88 AUD，利润减少 8.46/7.86 AUD。K/A 固定候选集合的投标与开工干预中，原动作相对新优选动作的预计损失超过 0.10 AUD 的有 17/368 和 20/234，均为预计损失。分时段指标、阈值、单笔冲击及后续传导见 [反馈诊断](../V6/feedback.md)。',
    '## 表七　对手改变策略时的条件最优响应',table(T7),
    'bid 是只改对手价格，schedule 是只改对手另一笔本地任务的时段。DC1_v_DC3 为指定组合，all_pairs 已含指定组合。投标动作变化包括在出价与弃标间切换。时段反转按假设承接时最低增量成本比较。表中统计的是原动作价表内、至少一种干预下有变化的组合，同一订单可涉及多个角色，不代表额外独立市场样本。',
    'V6_D 下改变对手单价，持续报价者中 K 306/366、A 67/86 存在最佳单价改变。只改对手排程时，持续投标者为 0/813 和 0/271，30 和 19 次投标变化均涉及放弃。开工改变且预期节约大于 0.10 AUD 的有 K 24/1,050 和 A 18/463。剔除任一预测分支超容量的组合后，仍有 K 41/1,050 和 A 32/348 例发生时段反转。115 个 A 组合因预报过量剔除，实际执行始终受 GPU 上限约束。',
    '逐单例子显示条件最优与实际收益的差异。Kestrel 14792 在给定对手提前后可从弃标转向报价 0.14，预计多得 1.9843 AUD。但原密封价未被改写且实际落标，后续利润差约 +0.000058 AUD。Alibaba 440259 的提前分支实际利润差 +1.075 AUD，但该例涉及 2.51 卡时的预报超量。20 条事先选择的分支与 9 条按反转案例选择的分支分列于 [对手诊断](../V6/response.md)。这些离线信息不进入在线决策。',
    '## 表八　原始窗口违约与经营损失',
    'Reference 是原窗口重跑，Zero 是忽略容量的本地立即开工，Unlimited 只取消容量限制，FreeTransfer 同时免传输费用和时延。Entry 放开无时隙准入，AllMobile 强制所有可迁移单发询价。Perfect 在隔离诊断调度器使用真实时长，冻结合同并限本地，EDF 采用本地最早截止优先，二者只与 Local 对照。早期没有更早的真实历史，Prior 为合成先验敏感性，原窗口 Prior 沿用旧合同生成函数，可能同时改变收入和交期。所有处理非正交，不能相加。',
    table(T8),
    '### 相对各自参照的平均变化',table(sub(dg,'dataset arm reference sla_n sla_h sla_penalty unstarted_n utilization profit','数据 干预 参照 违约单差 违约卡时差 罚金差 未启动差 利用百分点 平均利润差')),
    '### 新窗口的相同诊断与预热',table(ablate(test)),
    '新窗口 Cold、Prior 固定参考合同，History 只加载历史信息，Reference 再带入 24 h 系统状态。历史使 K 覆盖从 29.63% 到 49.93%，A 从 10.72% 到 12.12%。系统带入后 A 为 10.17%，显示只预热统计量会忽略队列成本。不同于旧前缀，K 在新窗口的未启动单本就几乎为零。',
    table(sub(p,'panel dataset sla_n_floor_pct sla_h_floor_pct sla_penalty_floor_pct already_late_fines_pct unstarted_fines_pct','面板 数据 零等违约单/实际% 零等违约卡时/实际% 零等罚金/实际% 先天逾期群实际罚金占比% 未启动群实际罚金占比%')),
    '## 版本配对结果与时间敏感性',
    '每列为平均差 [95% 区间]。百分率作百分点差。完整指标见 [配对数据](paired.parquet) 与 [Excel](arena_V1_V6.xlsx)。',
    table(sub(ci,'dataset arm reference ontime_work_pct trade_deal_n trade_competitive_pct profit','数据 方案 参照 按时卡时差 成交单差 经济竞争差 中心利润差')),
    table(wtable[wtable['方案'].isin([MAIN[0],MAIN[-1]])]),
    (ROOT/'FINDINGS.md').read_text(),
    '## 证据和局限',
    '通过 55 项 V1 测试和 24 项本阶段测试。逐次检查任务唯一、参考卡时、承诺价、单次罚金、交易收支、GPU 容量、物理负荷和发电平衡。另核对旧文件清单、配对任务哈希及冻结合同一致。初次预测列名冲突、初次评分错误和污染预热资格的分支已留档并更正。延期结算导致部分继续执行记录包含窗口外实占，已将卡时截在观察期末后重新评分。服务器 summary/revision_before 保留修订前记录。下载包在新目录通过 134 次小样本回放。另抽取每个版本两套数据各一次完整回放，12 次逐单和指标一致。V1 和 V2 尚无后加的 stopped 字段，仅忽略该列全空的模式差异和运行耗时。复核见 [独立重放](independent_replay.csv)。',
    '已跑完所列单因素和一个高负载、高迁移、低传输费组合。其余多因素笛卡尔积未做。单是迁移、传输、询价和资源四因素全组合就需 192×20 = 3,840 次回放。V1–V6 主运行累计工作进程用时约 6,600 秒，不含评分、排队和额外诊断。两窗口是固定条件样本，未穷尽时间，且后窗能看到早期已发布参考记录。结论不外推到全年或真实客户合同。',
    '[复算步骤](../README.md) · [统计公式与分母](../METRICS.md) · [每运行结果](runs.parquet) · [逐单配对指纹](hashes.csv) · [对手反应原始表](../V6/response/by_order.csv)'])


def workbook():
    cost=read('summary/near.csv')
    detail=pd.read_parquet(LAND/'runs.parquet')
    fil=metrics+'mae ratio trade_call_pct trade_multi_pct unstarted_pct feeder_pct sla_n sla_h unit_delivery_cost'.split()
    dat=detail[['tag','dataset','offset','seed']+fil]
    flow=stack('trade_flows_mean').query('tag in @MAIN').copy()
    flow[['owner','executor']]+=1
    classes=read('summary/strata_pooled.csv')
    a=stack('all_sd')
    legend=[
        ['阅读顺序','先看表一至八，再查分窗、配对差、单因素及回放分支。数据列的 % 已经乘 100。'],
        ['样本','Kestrel 1,205 单，Alibaba 613 单。两个 48 h 接单段分别带 24 h 系统预热和 72 h 清尾。'],
        ['误差','先按种子等权平均两个时窗，再对五个种子统计。每组均值与标准差单列。'],
        ['差值','arm 减 reference，百分率差为百分点，offset = −1 表示同种子跨窗。low 与 high 为均值的 95% t 区间。'],
        ['利润','金额 AUD。profit 是平均中心利润。客户收入、费用和罚金为四中心合计。表五是单中心。'],
        ['电力','MW、MWh、AUD/MWh。主干调峰只适用于共享支网。达限表示约束绑定。复制组的金额按单副本计。'],
        ['交易','多报价是同轮至少两家。经济竞争要求可换卖方、存在可胜正毛利且竞争压缩毛利。门槛单列。'],
        ['表七','bid、schedule 分别改对手单价、执行时间。组合数不能视为独立订单。持续报价只保留干预前后均提交的组合。'],
        ['表八','旧窗口用于复核，新窗口另列。Perfect 与 EDF 的单因素比较需参照 Local。空白为 NA。'],
        ['范围','首段旧窗口与新窗口日期不同，不能相减。原始中心从 0 编号，工作簿主表和流量从 1 编号。'],
        ['限制','虚拟 SLA、合成站点与配电参数。历史报价模型固定，未训练 Agent。详见 REPORT.md、METRICS.md 和各组配置。']]
    sheets={'阅读说明':pd.DataFrame(legend,columns=['项目','解释与分母']),
        '表一 场景':T1,'表二 合同':T2,'表三 履约':T3,'表四 市场':T4,'表五 中心':T5,
        '表六 供电':T6,'表七 对手':T7,'表八 原窗归因':T8,'新窗归因':ablate(test),
        '归一化账本':finance_avg(main),'主线分窗':wtable,'旧窗复核':original,
        '主线配对95CI':paired[paired.metric.isin(fil)],
        '主线均值与SD':simple(stats_frame(main,['mae','zero_work_pct','ontime_pct','ontime_work_pct','trade_call_n','trade_deal_n','trade_competitive_pct','sla_penalty','profit'])),
        '配置均值':simple(allarms),'配置标准差':simple(a),'逐次主指标':dat,
        '全部单因素配对':pairs[(pairs.offset==-1)&pairs.metric.isin(fil)],
        '服务与时长':classes,'中心均值':centers,'中心标准差':read('summary/dc_sd.csv'),
        '资金与迁移':flow,'交易路径':stack('funnel_mean').query('tag in @MAIN'),
        '竞争毛利门槛':read('summary/margin.csv'),'电价反馈':fb,
        '交易与电网':read('summary/electricity_ci.csv'),'单步经济门槛':read('V6/feedback/threshold_summary.csv'),
        '对手干预门槛':read('V6/response/thresholds.csv').query('tag in ["V6_B","V6_D"]'),
        '对手分支':read('V6/response/branches.csv'),'反转分支':read('V6/response/reversals.csv'),
        '固定报价检验':cost,'归因比例':read('summary/infeasible_mean.csv'),
        '原窗归因95CI':read('Diagnostic/original_paired.csv').query('offset==-1'),
        '新窗归因95CI':read('Diagnostic/test_paired.csv').query('offset==-1'),
        '电网压力':read('V6/feeder_dispatch_mean.csv'),'功率':read('V6/site_power_mean.csv'),
        '全部均值':allarms,'全部标准差':sds}
    path=LAND/'arena_V1_V6.xlsx'
    with pd.ExcelWriter(path,engine='xlsxwriter',engine_kwargs={'options':{'strings_to_formulas':False,'strings_to_urls':False}}) as writer:
        wb=writer.book
        top=wb.add_format(dict(font_name='Microsoft YaHei',bold=True,bg_color='#15314D',font_color='white',valign='vcenter',align='center'))
        textcell=wb.add_format(dict(font_name='Microsoft YaHei',font_size=10,text_wrap=True,valign='vcenter'))
        num=wb.add_format(dict(num_format='#,##0.0000;[Red]-#,##0.0000;0',font_name='Calibri',font_size=10))
        for i,(name,t) in enumerate(sheets.items()):
            t=t.replace([np.inf,-np.inf],np.nan)
            t.to_excel(writer,sheet_name=name,index=False,header=False,startrow=1)
            ws=writer.sheets[name];ws.freeze_panes(1,min(2,len(t.columns)-1))
            ws.set_tab_color('#008A88' if i<9 else '#6B8CA2')
            ws.hide_gridlines(2);ws.set_zoom(90)
            ws.set_row(0,29); ws.set_default_row(21 if i>1 else 54)
            ws.autofilter(0,0,len(t),len(t.columns)-1)
            for ix,col in enumerate(t.columns):
                ws.write(0,ix,col,top)
                def width(v):return sum(2 if ord(c)>127 else 1 for c in str(v))+3
                dim=min(43,max(13,width(col),t[col].head(200).map(width).max()))
                if i==0:dim=24 if ix==0 else 116
                if i==1 and ix>=2:dim=39
                ws.set_column(ix,ix,dim,num if t[col].dtype.kind=='f' else textcell)
                if 2<=i<=6 and t[col].dtype.kind=='f':
                    ws.conditional_format(1,ix,len(t),ix,dict(type='data_bar',bar_color='#C3DFE9',bar_solid=True))
            ws.set_landscape();ws.fit_to_pages(1,0);ws.repeat_rows(0)
    wb=load_workbook(path,read_only=True,data_only=True)
    assert wb.sheetnames==list(sheets)
    for k,t in sheets.items():
        assert wb[k].max_row==len(t)+1 and wb[k].max_column==len(t.columns),k
    assert abs(wb['表五 中心'].cell(2,11).value-T5.iloc[0,10])<1e-9
    wb.close()
    print(path,len(sheets),'sheets verified')
if __name__=='__main__':
    reports()
    summary()
    workbook()

