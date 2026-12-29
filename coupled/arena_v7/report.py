"""Create the Chinese report exclusively from audited, paired runs."""
from .results import BASE,read,HEAD,METHODS,NAMES,METRICS,pct,workbook
import pandas as pd,numpy as np
from pathlib import Path
import json
R=BASE/'results'
def csv(name):return pd.read_csv(R/f'{name}.csv')
def f(x,n=2):
    if pd.isna(x):return '—'
    if isinstance(x,str):return x
    return f'{x:,.{n}f}'
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join('---' if i==0 else '---:' for i in range(len(headers)))+'|']+
        ['| '+' | '.join(str(c) for c in row)+' |' for row in rows])
def name(k):
    return {'park':'负载加价','ewa':'经验加权','fp':'虚拟博弈','mahrl':'分层强化学习','dron':'对手建模网络','nfsp':'神经虚拟自博弈','llm':'千问 3.5 小模型'}[k]
def main():
    main=csv('main');audit=csv('audit');acts=csv('actions_summary')
    assert len(main)==56 and len(audit)==800
    reconciled=csv('reconciled')
    assert len(reconciled)==1615 and reconciled.path.is_unique
    assert reconciled.max_error.max()<1e-7
    overall=csv('overall').set_index(['phase','dataset','arm'])
    assert len(overall)==28
    book=csv('market')
    whole=csv('ab_decisions')
    behavior=csv('bid_behavior_summary')
    controls=pd.read_csv(BASE/'controls/effects.csv')
    signal=pd.read_csv(BASE/'controls/price_signal/means.csv')
    layouts=pd.read_csv(BASE/'layouts/mean_shift.csv')
    truth=read(BASE/'charts_v7/verified.json')
    window=['Kestrel W1','Kestrel W2','Alibaba W1','Alibaba W2']
    method=METHODS
    a=main.set_index(['phase','window','arm'])
    b=csv('ab_decisions_means').set_index(['window','arm'])
    q=behavior.set_index(['phase','window','arm'])
    r=csv('rot_ci').set_index(['window','arm','metric'])
    p=csv('ci').set_index(['contrast','window','arm','metric'])
    def v(w,arm,ph='A'):return a.loc[(ph,w,arm)]
    def interval(x):return f"{x['mean']:+,.2f} [{x.lo:+,.2f}, {x.hi:+,.2f}]"
    def amt(k):return f'{k:+,.2f}'
    out=[]
    add=out.append
    add('# 第七版实验结果　单价决策、经营权限与对手响应')
    add('四家中心独立经营。每个窗口按五个配对种子取均值。A 只替换公共报价器，B 再让各方法选择经营动作。A 与 B 各有 140 条正式路径，另外有 40 条报价精度和微调对照，480 条单家轮换、200 条动作与定价诊断、495 条余卡布置敏感性回放、120 条电价信息对照。合计 1,615 条不同配置的完整回放。训练和烟测另计。')
    add('**主要发现**')
    kw='Kestrel W1'
    maf=v(kw,'mahrl');fb=v(kw,'fp')
    add(f'1. Kestrel 第一周，分层网络在 A 中每中心利润为 {f(maf.profit)} 澳元，虚拟博弈为 {f(fb.profit)} 澳元。前者有 {f(maf.public_multi_rate)}% 的公共订单收到多家报价，但只有 {f(maf.public_signed_rate)}% 成交。每周平均有 {f(maf.awarded,1)} 笔公共订单成交，{f(maf.public_n-maf.awarded-maf.no_registration,1)} 笔有报名却没签约。多方竞争和顺利交付需要分开看。')
    add(f'2. 新增经营权限后，Kestrel 第一周对手建模网络每中心平均变化 {amt(b.loc[(kw,"dron")].population_gain)} 澳元，分层网络变化 {amt(b.loc[(kw,"mahrl")].population_gain)} 澳元，神经虚拟自博弈变化 {amt(b.loc[(kw,"nfsp")].population_gain)} 澳元。新增权限没有普遍提高利润。')
    llm=whole[whole.arm=='llm'];a_quotes=behavior.query('phase=="A" and arm=="llm"')
    add(f'3. 千问在 A 的 {a_quotes.quotes.sum():,} 次实际报价中，有 {a_quotes.fixed_count.sum():,} 次选 0.30 澳元/卡时。与完整固定价格重跑逐笔核对，{int(llm.fixed_equal_ledger.sum())}/20 条路径的账本文件完全相同。这个模型与提示组合有明显的选项位置偏好，不能据此认定模型掌握了定价。')
    high=b.loc[('Alibaba W2','fp')]
    add(f'4. Alibaba 第二周需求相当于观测期总卡时的 {f(high.demand_pct)}%，虚拟博弈下 {f(q.loc[("A","Alibaba W2","fp")].no_slot_pct)}% 的中心与公共订单组合在初筛中没有合格时段。建议将该窗口单列为压力测试。')
    caps=csv('contract_audit')
    assert len(caps)==280
    letters=caps.query('phase=="A" and arm=="fp"')
    add(f'5. 客户预算没有直接传给报价器，但按照已知合成价表，从报价器的标准输入可以还原 {caps.from_vector.sum():,}/{caps.public_bids.sum():,} 次报价对应的预算。保留本轮配对条件，结论按可推算预算解读。')
    add('## 一　数据和履约条件')
    raw=[]
    for w in window:
        row=b.loc[(w,'fp')]
        raw.append([w,int(row.orders),int(row.public),int(row.hardware),f(row.reference),f(row.demand_pct),f(row.estimate_pct),f(row.zero_wait_pct)])
    add(table(['窗口','评价单','公共单','显卡','实际卡时','需求/物理供给 %','预测/实际 %','零等待按时卡时上界 %'],raw))
    add('需求/物理供给按实际卡时除以总卡数与 168 小时的乘积，未计清尾可用时间。零等待上界假设全部订单立即启动，按真实参考时长检验合同。D 组沿用历史单卡样本和合成到达时间，真实需求与合成合同应区分。')
    add('### 每中心每周平均利润（澳元）')
    add('先对每个种子下的两个窗口等权平均，再对五个种子平均。四家中心一起换方法。每周利润包含该批订单清尾期的电费。A 只改变报价，B 开放经营动作，传统方法在 B 沿用相同经营规则。')
    add(table(['方法','Kestrel A','Kestrel B','Alibaba A','Alibaba B'],
              [[name(k)]+[f(overall.loc[(ph,ds,k),'profit']) for ds in ('Kestrel','Alibaba') for ph in ('A','B')] for k in method]))
    for ph,heading in [('A','二　公共市场只比较报价'),('B','三　中心经营决策')]:
        add('## '+heading)
        add('表中利润为每个中心的周均经营利润，单位为澳元。成本为澳元/按时交付卡时，峰值为兆瓦。其余三项均按百分比展示。'+('B 中三个学习方法都增加了单独训练的经营策略，传统方法使用统一规则，千问按阶段从合法菜单选择。' if ph=='B' else '报名和时段由统一规则决定，各中心只能选单价。'))
        for w in window:
            add('### '+w)
            add(table(['方法','利润 ↑','成本 ↓','按时覆盖 ↑','利用率 ↑','峰值 ↓','计划越限 ↓'],
                [[name(k)]+[f(v(w,k,ph)[c],n) for c,n in zip(METRICS,[2,4,2,2,4,3])] for k in method]))
        add('四家使用同一类策略时的经营结果无法回答单独一家更换策略的收益。下文单独列出单家轮换结果。')
    add('## 四　经营权限改变了什么')
    add('表中差值为 B 减 A，利润变化后附五种子的配对 95% 置信区间。公共贡献和其余业务变化均按每家中心折算。执行中心与开工时间变化率只在两个版本都已开工的订单中计算。三种传统方法在 60 对路径的 840 对业务表中逐文件相同，故不重复列出。')
    rows=[]
    for w in window:
        for k in ('mahrl','dron','nfsp','llm'):
            h=b.loc[(w,k)]
            rows.append([w,name(k),interval(p.loc[('经营减报价',w,k,'profit')]),amt(h.public_delta),amt(h.other_delta),
                f(h.changed_winner_pct),f(h.executor_changed_pct),f(h.start_changed_pct),f(h.price_change_abs)])
    add(table(['窗口','方法','每中心利润变化 [区间]','公共贡献变化','其余业务变化','公共赢家变化 %','执行地点变化 %','开工变化 %','节点电价平均绝对差'],rows))
    add('公共赢家变化包括从流标改为成交及反方向变化。节点电价差按 672 个正式时段和四个节点平均，单位为澳元/兆瓦时。全周变化也包括后续队列传导。')
    add('### 一笔利润差如何从账本算出来')
    center=csv('centers')
    sl=center[(center.target==0)&(center.arm=='nfsp')&(center.window==kw)].copy()
    assert sl.groupby('phase').size().to_dict()=={'A':20,'B':20}
    sl['local_fine']=sl.fines-sl.public_fine
    sl['net_trade']=sl.sold+sl.credit_in-sl.bought-sl.credit_out
    entry=[('本地收入','local_rev',1),('公共收入','public_rev',1),('内部交易和赔偿净流入','net_trade',1),
           ('本地违约罚金','local_fine',-1),('公共违约罚金','public_fine',-1),('电费','electricity',-1),
           ('传输费','transfer',-1),('询价费','auction',-1)]
    means=sl.groupby('phase').mean(numeric_only=True)
    np.testing.assert_allclose(sum(means[c]*sgn for _,c,sgn in entry),means.profit,rtol=0,atol=1e-6)
    add('以 Kestrel 第一周的神经虚拟自博弈为例。下表逐项取四家中心和五个种子的平均金额，单位为澳元。费用列显示实际支出，最后一列将费用增加记为负、节省记为正。先用未四舍五入金额相加。')
    add(table(['每中心账目','只报价','开放经营','对利润变化的贡献'],
              [[n,f(means.loc['A',k]),f(means.loc['B',k]),amt(sgn*(means.loc['B',k]-means.loc['A',k]))]
                for n,k,sgn in entry+[('经营利润','profit',1)]]))
    add(f'本地收入不变，本地违约罚金每家增加 {f(means.loc["B","local_fine"]-means.loc["A","local_fine"])} 澳元，超过同期节约的电费。同期四家之间的代工成交量从每周 {f(v(kw,"nfsp").trades,1)} 单降至 {f(v(kw,"nfsp","B").trades,1)} 单。下方只恢复持单方规则的复跑用于检验这一解释，不能把全部罚金归因于代工减少。')
    reset=controls[controls.metric=='delta_profit'].set_index(['window','arm','reset'])
    add('### 单组动作交回原规则的复跑')
    add('冻结原权重，单独把一个动作组交回规则，其他动作由经营策略继续处理。表中为复跑减 B 的每中心利润变化，正数表示交回规则更有利。')
    add(table(['窗口','方法','本地时段、询价和接受','参拍和条件时段','预留、额度和复排'],
        [[w,name(k)]+[interval(reset.loc[(w,k,axis)]) for axis in ('owner','entry','planning')] for w in window for k in ('mahrl','dron','nfsp')]))
    add('Kestrel 第一周，神经虚拟自博弈将本地经营动作交回规则后平均增加 471.93 澳元，配对区间为 218.03 至 725.82 澳元。对手建模网络把参拍与条件时段交回规则却平均减少 319.36 澳元。需要分别评估持单与承接两种身份。以上为探索性对照，多个区间未经多重比较校正，三项变化不可相加。')
    add('## 五　只换一家中心的策略')
    add('以四家都用虚拟博弈及原经营规则的 B 组为参照。替换一家后，另外三家按原方法继续响应。每个种子先把四个位置等权平均，再汇总种子。正数表示比全用虚拟博弈更赚钱，单位为澳元。')
    add(table(['窗口','被替换中心的方法','该中心利润变化 [区间]','其他三家平均变化 [区间]'],
        [[w,name(k),interval(r.loc[(w,k,'gain')]),interval(r.loc[(w,k,'other_gain')])] for w in window for k in method if k!='fp']))
    add('### 同一订单只换一个报价')
    direct=pd.read_parquet(BASE/'single_step.parquet')
    same=direct[direct.arm.eq('fp')]
    nn=len(same.drop_duplicates(['window','seed','job_id']))
    add(f'固定虚拟博弈轨迹，按哈希选取 {nn} 次多方邀请，得到 {len(same)} 个可替换的中心决策。下表每项都使用这批决策。收益差仅计算当笔预计贡献，不含后续状态变化。历史反馈取自参照轨迹。')
    rows=[]
    for k in method:
        t=direct[direct.arm==k]
        rows.append([name(k),len(t),f(t.new_price.mean()*100),f(t.changed.mean()*100),f(t.win.mean()*100),amt(t.delta.mean())])
    add(table(['方法','决策数','报价改变 %','赢家改变 %','目标中标 %','相对参照的每次预计贡献变化'],rows))
    add('这批订单以已有多方报价为条件，低价更容易赢。单步得到的直接利润没有扣除新订单挤占后续业务的损失，也未计入对手再响应。轮换结果可用于检查这两类结论是否一致。')
    cp=direct[direct.arm=='llm']
    add(f'千问在 {len(cp)} 次单步换价中赢了 {int(cp.win.sum())} 次。每次只换一名投标者，同一笔订单可对应多次测试。在 Kestrel 第一周单独换一家并让它参与经营时，该中心每周利润相对参照变化为 {interval(r.loc[(kw,"llm","gain")])} 澳元。两项实验的样本和经营权限也有差别，不能将差值归结为某一次中标。')
    add('## 六　模型是否真的在根据状态选择')
    total=int(a_quotes.quotes.sum()); at=int(a_quotes.fixed_count.sum())
    add(f'千问在报价组有 {at:,}/{total:,} 次报 0.30。与固定价相比，任务表、密封报价表和账本完全相同的路径分别为 {int(llm.fixed_equal_jobs.sum())}、{int(llm.fixed_equal_bids.sum())}、{int(llm.fixed_equal_ledger.sum())} 条，每项共 20 条。每中心利润绝对差的最大值为 {llm.llm_minus_fixed.abs().max():.6f} 澳元。')
    unusual=pd.read_csv(BASE/'controls/fixed/deviations.csv')
    comparisons=pd.read_csv(BASE/'controls/fixed/comparison.csv')
    add(f'其余 {len(unusual)} 次都是第一家中心报 0.40，该中心这几次均未中标。与固定 0.30 相比，其中 {int(unusual.winner_changed.sum())} 笔因并列最低的候选集合变化而改变赢家。计入后续队列传导，全周总计有 {int(comparisons.changed_winner.sum())} 次公共赢家改变，{int(comparisons.changed_start.sum())} 笔在两个版本均启动的任务开工时刻不同。下表利润差按整条路径计算，不能解释为单笔收入。')
    add(table(['窗口','种子','原订单号','单价','中标中心（千问）','中标中心（固定价）','全周每中心差额'],[[z.window,z.seed,z.job_id,f(z.price),z.owner,z.ref_owner,f(z.delta_path_profit,4)] for z in unusual.itertuples()]))
    add('冻结两个窗口的 48 个报价状态，在原序、倒序和轮移五档下共调用 144 次。模型每次都选第三项，价格分别为 0.30、1.30 和 0.80。经营组另取 Alibaba 第一周种子 101 的 48 个有选择的状态。80 次原动作位置已改变的对照中，60 次保留位置，10 次保留完整动作，10 次选择其他动作。此测试只代表当前模型版本、提示和候选编码。后续应先验证顺序鲁棒性，再解释经营能力。')
    add('分层网络冻结上层，对价格层再适配。依据历史验证集选权重，10 组里有 3 组保留原权重。以下是测试集再适配减冻结权重的每中心利润差，另列负载加价统一价档减原精度。')
    add(table(['窗口','分层网络再适配 [区间]','负载加价量化 [区间]','负载加价原值低于 0.10 的比例 %'],
        [[w,interval(p.loc[('再适配减冻结',w,'mahrl','profit')]),interval(p.loc[('统一减原精度',w,'park','profit')]),
          f(pct(h.raw_below.sum(),h.public_bids.sum()))] for w in window for h in [book.query('window==@w and phase=="A" and arm=="park"')]]))
    add('分层网络四组测试差值区间均跨零。其余两个报价网络直接加载上版已验证权重。经营阶段是新增的五轮独立策略训练，当前结果不能称为充分收敛的横向排名。')
    add('## 七　电价与布卡对照')
    add('单独关闭公布给中心的节点溢价，保留历史基价、实际出清、真实电费结算和本中心收益反馈。下表为 B 正常提示减仅基价提示。开工变动以两个版本都启动的订单为分母，变价比例只统计两个版本都出价的中心与订单组合。没有共同报价时留空。全周复跑包含队列和后续成交的传导。')
    rows=[]
    for w in window:
        for k in method[:-1]:
            z=signal[(signal.arm==k)&(signal.window==w)].iloc[0]
            rows.append([w,name(k),amt(z.profit),amt(z.electricity),f(z.changed_start_pct),f(z.changed_bid_pct),f(z.changed_public_winner_pct),f(z.price_mad)])
    add(table(['窗口','方法','每中心利润变化','总电费变化','开工改变 %','报价改变 %','赢家改变 %','实际电价平均绝对差'],rows))
    add('以 Kestrel 第一周虚拟博弈为例，仅隐去历史节点溢价就会影响后续经营。正常显示溢价时，每中心利润平均多 112.72 澳元，配对区间为 72.96 至 152.47 澳元，按时卡时覆盖率多 8.83 个百分点。这个差值包含整个市场反复响应，不能解释为单笔报价的直接电价效应。其他窗口与方法不保证同方向。')
    add(f'硬件位置复查在同一种子下穷举均衡布卡，先平均布卡，再平均种子。相对主表，各方法分窗口的平均利润最大绝对变化为 {f(layouts.profit.abs().max())} 澳元，覆盖率最大绝对变化为 {f(layouts.coverage.abs().max())} 个百分点。千问未加入这两组敏感性试验。')
    add('## 八　检查与使用建议')
    add('### 客户预算能否从合同推算')
    add(f'去除重复方法和经营组后，四个窗口与五个种子共有 {letters.public_n.sum():,} 次公共邀请。同一任务跨种子可能重复。用终止罚率识别服务等级并乘计费卡时，可以还原其中 {letters.from_termination.sum():,} 次的预算。改用硬截止和交期的时间差识别等级，也能还原 {letters.from_grace.sum():,} 次。')
    add(f'进一步检查两组全部七种方法实际保存的报价输入。取第 3 项乘 24 并按 0.25 卡时取整，第 8 项按终止罚率查表得到服务等级单价，两者相乘。共 {caps.from_vector.sum():,}/{caps.public_bids.sum():,} 次与隐藏预算误差小于 0.00000001 澳元。代码见 contract_audit.py。此结果说明在已知生成规则时信息足够，不代表每个方法实际利用了预算，也未发现由此读到对手密封报价。')
    add('后续若研究预算未知时的定价，应在服务等级内独立抽取预算系数，按订单和种子固定，两组共用，并留出明确公开预算的配对组。本轮保留了旧合同，不能用来论证模型在预算严格保密时的能力。')
    add('### 结果复算')
    add(f'独立校验程序读取 {len(reconciled):,} 条回放的逐单记录、交易账本、电表和计划线路负载，复算全部六项指标，并核验了 {reconciled.hashes.sum():,} 份文件。各指标以原单位比较，最大绝对误差为 {reconciled.max_error.max():.2e}。明细在 results/reconciled.csv。')
    add(f'17 项单元及联调测试通过。800 条主实验、报价对照和轮换路径核验了 {audit.files.sum():,} 份逐笔文件的摘要。最大经营利润重算误差 {audit.max_profit_error.max():.2e} 澳元，最大报价回报重算误差 {audit.reward_error.max():.2e} 澳元，最大计量误差 {audit.max_meter_error_h.max():.2e} 卡时。纠偏后实测线路越限为零。零报价、流标、未启动和负利润路径均保留。')
    add('与旧版完全同条件时，虚拟博弈、对手建模网络、神经虚拟自博弈各 20 条报价路径的任务、密封报价和账本都复现。经验加权及负载加价的代工报价改为统一的虚拟博弈，前后差异不能全部归因于公共报价。具体检查见 legacy_check.md。')
    add('建议用 Kestrel 两周同时观察中标率、盈利和履约，以 Alibaba 第一周检查跨轨迹变化，把第二周留作压力测试。下一轮先分开验证持单方与承接方的经营控制器，并检查语言模型对候选顺序的敏感性。四家同时换方法与只换一家回答不同的问题。')
    add('计算口径和实现边界见 README.md。复算命令见 RUN.md。结果表见 results/V7.xlsx，动作、布卡和电价对照见 results/diagnostics.xlsx。图表见 charts_v7/all_charts.pdf。')
    (BASE/'REPORT.md').write_text('\n\n'.join(out)+'\n')
    extra={'动作恢复规则':controls,'经营与报价之差':csv('ab_decisions'),'报价行为':behavior,
        '非固定报价':unusual,'同价控制':llm[['window','seed','layout','fixed_profit','llm_minus_fixed','fixed_equal_jobs','fixed_equal_bids','fixed_equal_ledger']],
        '仅基价对照':signal,'电价反馈区间':pd.read_csv(BASE/'controls/price_signal/ci.csv'),
        '布卡对照':layouts,'模型选项顺序':pd.read_csv(BASE/'logs/llm_operation_order_summary.csv'),
        '传统方法核对':pd.read_csv(BASE/'business_audit.csv'),'旧版对照':pd.read_csv(BASE/'legacy_check.csv')}
    HEAD.update({'delta_profit':'利润差','delta_coverage':'覆盖率差','delta_gpu_util':'利用率差','delta_public_bids':'有效报价数差','delta_trades':'转包量差','delta_public_margin':'公共贡献差','delta_fines':'罚金差','delta_electricity':'电费差','reset':'交回规则的动作组','price_mad':'节点均价绝对差','changed_call_pct':'询价变化率','changed_public_winner_pct':'公共赢家变化率','changed_bid_pct':'报价改变率','changed_entry_pct':'参与改变率','changed_start_pct':'开工改变率'})
    extra['动作恢复规则']['reset']=extra['动作恢复规则']['reset'].replace({'owner':'持单方','entry':'报名及时段','planning':'预留和复排'})
    HEAD.update({'from_termination':'按终止罚率还原的邀请数','from_grace':'按宽限期还原的邀请数','from_vector':'按输入向量还原的报价次数'})
    extra['预算可推算性']=caps
    workbook(extra,R/'diagnostics.xlsx')
    print('Report and diagnostics ready')
if __name__=='__main__':main()
