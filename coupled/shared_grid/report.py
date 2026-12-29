"""Regenerate a searchable Chinese report directly from the recorded tables."""
from inputs_sg import CFG,ROOT,R,pd,np
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from PIL import Image
import re
for label,w in [('sc',400),('bd',700)]:
    pm.registerFont(TTFont(label,str(ROOT/f'fonts/noto{w}.ttf')))
def rd(st):return pd.read_csv(R/(st+'.csv'))
m,h,ctr=map(rd,['main','holdout','holdout_centers'])
eff=rd('holdout_effects')
front=rd('effects')
rev=rd('reversals')
names=['Kestrel H100','Alibaba Spot A100']
ds=['kestrel','alibaba']
tiers=['original','loose','medium','tight']
zh=['原始','宽松','中等','紧张']
nums=['profit','cost','coverage','peak','plan_over']
W,H=A4;X=43;Y=W-2*X
cv=canvas.Canvas(str(ROOT/'summary.pdf'),pagesize=A4)
cv.setTitle('共享供电约束下的四中心算电竞合实验')
cv.setAuthor('Shared Grid 实验记录')
navy='#14354D';teal='#007567';amber='#A74724';ink='#243F53';grey='#486578'
def txt(x,y,s,sz=10,c=ink,b=False,align='l',maxw=None):
    font='bd' if b else 'sc'
    if maxw is not None: sz=min(sz,sz*maxw/max(1,pm.stringWidth(s,font,sz)))
    cv.setFillColor(HexColor(c));cv.setFont(font,sz)
    {'l':cv.drawString,'r':cv.drawRightString,'c':cv.drawCentredString}[align](x,H-y,s)
def box(x,y,w,h,col):
    cv.setFillColor(HexColor(col));cv.rect(x,H-y-h,w,h,stroke=0,fill=1)
def wrap(s,sz,w):
    lines=[];cur=''
    for unit in re.findall(r'[0-9A-Za-z.,%±−+·αΓμ/₀-₉]+|.',s):
        if pm.stringWidth(cur+unit,'sc',sz)>w and unit not in '。，、）就；':
            lines.append(cur.rstrip());cur=''
        cur=(cur+unit).lstrip()
    if cur:lines.append(cur)
    return lines
def page(id,tag,title,opening):
    global i,y
    i=id
    cv.bookmarkPage(str(i));cv.addOutlineEntry(title,str(i))
    txt(X,32,'多算力中心仿真    /    算电耦合市场',9,teal,True)
    txt(W-X,32,'SHARED GRID     •     B75     /     4 DC',8.8,grey,True,'r')
    box(X,42,Y,1,'#C9DCDD')
    txt(X,69,f'{i:02}    /    '+tag,10,teal,True)
    txt(X,103,title,22,navy,True,maxw=Y)
    y=115
    para(opening,11.1)
def end(source):
    global y
    print('Page',i,'bottom',round(y))
    assert y<773,(i,y)
    txt(X,785,'核查文件    '+source,8.05,grey,maxw=Y)
    box(X,797,Y,.65,'#C9DCDD')
    txt(X,815,'P2P-CSM (Batch Adapted)     /     NDANE (Adapted)',8.3,grey)
    txt(W-X,815,f'{i:02}     /     10',9,navy,True,'r')
    cv.showPage()
def para(s,sz=10.4,c=ink):
    global y
    for x in wrap(s,sz,Y):
        y+=sz*1.57;txt(X,y,x,sz,c)
    y+=6
def note(s):para(s,8.9,grey)
def head(s):
    global y
    y+=21;txt(X,y,s,13.2,navy,True);y+=9
def panel(a,s,warn=False):
    global y
    z=wrap(s,10.2,Y-28);height=35+len(z)*15.6
    y+=8;box(X,y,Y,height,'#FCF1E8' if warn else '#E5F4F0')
    col=amber if warn else teal
    box(X,y,3,height,col);txt(X+12,y+16,a,10.8,col,True)
    for j,t in enumerate(z):txt(X+12,y+33+j*15.6,t,10.2,ink)
    y+=height+4
def table(columns,rows,widths,em=(),sz=9.35,hgt=22,left=(0,)):
    global y
    widths=Y*np.array(widths)/sum(widths)
    for j,row in enumerate([columns]+rows):
        high=j-1 in em
        bg=navy if j==0 else '#E2F2ED' if high else '#EFF4F7' if j%2 else '#FAFCFD'
        color='#FFFFFF' if j==0 else teal if high else ink
        box(X,y,Y,hgt-.5,bg)
        x=X
        for k,(s,width) in enumerate(zip(row,widths)):
            txt(x+6 if k in left else x+width-6,y+hgt*.66,str(s),sz,color,j==0 or high,
                'l' if k in left else 'r',width-10)
            x+=width
        y+=hgt
    y+=5
def figure(name):
    global y
    p=ROOT/'figures'/f'{name}.png'
    w,h=Image.open(p).size
    height=Y*h/w
    cv.drawImage(str(p),X,H-y-height,Y,height);y+=height+4
def val(x,n=2):
    return format(x,',.'+str(n)+'f').replace('-','−')
def signed(x,n=2):return ('+' if x>0 else '')+val(x,n)
def cell(v,n):return val(v.mean(),n)+' ± '+val(v.std(),n)
def tab(f,d):
    q=f[(f.dataset==d)&(f.tier=='medium')]
    rows=[]
    for tag,name in [('S1','S1   本地 · 固定价'),('S3','S3   本地 · 反馈价'),('ND','ND   本地 · 反馈价'),('S2','S2   交易 · 固定价'),('S4','S4   交易 · 反馈价')]:
        x=q[q.method==tag];assert len(x)==5
        rows.append([name]+[cell(x[a],n) for a,n in zip(nums,[2,4,3,5,3])])
    table(['方法','经营利润 ↑','单位成本 ↓','覆盖率 % ↑','系统峰值 MW ↓','计划越限 % ↓'],rows,[91,103,83,80,89,77],em=(1,2),sz=8.45,hgt=23)
def interval(q,n):
    return signed(q['mean'],n)+'   ['+val(q.low,n)+', '+val(q.high,n)+']'
def ef(d,c,k):
    return eff.query('dataset==@d and tier=="medium" and contrast==@c and metric==@k').iloc[0]
page(1,'要点','共享供电约束下的四中心算电竞合实验','共享容量确实改变了任务执行和买卖选择。中等供电档下，允许跨中心交易使两套数据的按时工作量覆盖率都提高，但平均经营利润的配对区间都跨过零。')
panel('最清楚的变化发生在排队环节','在中等档、电价反馈及交易均开启时，Kestrel 有 84.58% 的时间出现空闲 GPU 因供电不足而无法开工，Alibaba 为 64.61%。外部安全校核与实际启动约束生效，400 场回放均无实际线路越限。')
head('校准期之外，开放交易产生多大影响？')
rows=[]
for d,name in zip(ds,names):
    r=h.query('tier=="medium" and dataset==@d and method=="S4"')
    rows.append([name,val(r.traded.mean()),interval(ef(d,'trade','profit'),2),interval(ef(d,'trade','coverage'),3)])
table(['任务轨迹','远程执行 GPU·h','每中心利润变化 AUD','覆盖率变化 · 百分点'],rows,[106,103,150,155])
note('同一反馈电价规则下，S4 减 S3。表中为五个配对种子的均值和双侧 95% t 区间。远程执行量为 S4 的全市场均值。')
head('三个结果分别回答三个问题')
para('谁影响了谁？当观察中心的交易额度设为零、对手的可售额度减半时，它仍受到共享供电和电价变化影响。两套数据中，观察中心利润变化绝对值的均值分别为 97.10 和 130.62 AUD。')
para('电价反馈带来了多少收益？同样允许交易时，加入价格反馈后每中心平均利润分别减少 3,542.94 和 3,403.44 AUD。差额主要来自模拟容量附加费。价格与行为同时改变，需要拆开解读。')
para('两种方法还有多接近？同为本地调度，NDANE 和 P2P-CSM 分别有 22.81% 和 40.00% 的订单开工时间不同。两者的平均利润及覆盖率差异仍未超出五种子区间的波动范围。')
panel('适用范围','结论依据严格留出期的中等档。另保存完整 B75 窗口和四档容量。批任务合同、电网与容量报价是仿真设定，不能据此推断真实企业亏损。报告不把允许交易的 S4 与不交易的 NDANE 直接排名。',True)
head('阅读顺序')
note('第 2–3 页为统一主表和效应。第 4–5 页解释供电约束与价格。第 6–8 页追踪交易分配、对手干预与决策反转。第 9 页列出失败案例和审计。第 10 页保留全窗口对照。')
end('results/holdout.csv    ·    holdout_effects.csv    ·    holdout_actions.csv    ·    isolated.csv    ·    audit.csv')
page(2,'统一主表   /   中等供电档','相同网络和交易权限下的比较','S1 至 S4 为 P2P-CSM 批任务适配的四种机制开关。ND 表示 NDANE 本地适配版。浅绿色两行为同一网络、同样禁止交易且均有电价反馈的直接对照。')
for d,name,n,t in zip(ds,names,['7,735','13,106'],[624,3048]):
    head(f'{name}    /    {n} 单，{t:,} 小时')
    tab(h,d)
note('均值 ± 样本标准差。每中心利润单位为 AUD/窗口，交付成本为 AUD/按时 GPU·h。系统指标按全市场计算。两套轨迹独立运行，窗口不同，利润不跨数据集比大小。')
head('如何理解相近的交付结果？')
para('NDANE 逐家考虑自身用电对节点电价的影响。P2P-CSM 本地版本按价格信号移峰。两者都受相邻时段可延期额度和同一个整单执行器约束，日内调整并不保证多交付任务。')
para('按时覆盖按实际参考卡时加权。Alibaba 的 509 个超过 24 小时的订单占原始全窗 65.70% 的卡时，历史估时生成的交期对长任务偏紧。原始供电档的 S4 在留出期也仅覆盖 5.08%。')
panel('未达阈值的样本','Kestrel 中等档、种子 104 的 NDANE 在留出第 8 天达到内层上限。主表保留末次计划经安全确认后的执行结果。提高迭代上限的复算单列于第 9 页。',True)
end('main_results.xlsx    ·    results/holdout.csv    ·    results/holdout_actions.csv    ·    results/nd_failure.csv')
page(3,'配对统计','交易、电价和容量各自改变了什么？','所有差值先在同一轨迹、归属、合同、物理容量及种子内计算。以下区间只统计五个仿真种子之间的变动，不能外推至其他月份、电网或真实合同。')
for d,label in zip(ds,names):
    head(label+'    /    留出期中等档')
    rows=[]
    for label,k in zip(['开放交易    S4 − S3','打开反馈    S4 − S2','交互效应    S4 − S3 − S2 + S1','本地调度    ND − S3','共享容量    S4 中等 − S4 原始'],['trade','feedback','interaction','ND-S3','S4-original']):
        rows.append([label,interval(ef(d,k,'profit'),2),interval(ef(d,k,'coverage'),3)])
    table(['配对对照','利润差 AUD 及 95% 区间','覆盖率差 · 百分点及 95% 区间'],rows,[158,180,170],em=(0,),hgt=21.5,sz=9.1)
para('交互项衡量反馈价下的交易效应与固定价下交易效应之差。两组利润交互项均为负，覆盖率交互项的区间都跨零。交易的经济价值对收费机制敏感。')
head('把电价反馈差额分成两部分')
rows=[]
for d,name in zip(ds,names):
    q=rd('tariff_split').query('dataset==@d and tier=="medium" and window=="holdout"')
    rows.append([name,*[signed(q[k].mean()) for k in ['total_effect','capacity_charge_effect','remaining']]])
table(['轨迹','利润差 S4 − S2','其中容量收费贡献','其余差额'],rows,[129,123,145,108])
note('按 S4 实际电量计价，单列其日前容量附加费。其余差额含执行变化、基本电费及违约罚金等。此项为账本分解，所有策略均已重新规划和执行。')
end('results/holdout_effects.csv    ·    holdout_paired_raw.csv    ·    tariff_split.csv')
page(4,'供电架构与校准','公共上游线路如何影响四家中心？','旧 IEEE 30 是多电源网状网络。IEEE 33 的首条支路覆盖四个接入点，但原始剩余容量至少 2.23 MW，远大于四家满载功率。新实验保留 33 节点网络，在根节点上游增加一道总供电限制。')
head('把同一份供电额度分给所有中心')
para('四家分别接入 20、5、33、24 号节点。新增 0→1 接口承载背景和四家用电，毛限额为当期背景负荷加 F。F 已扣除背景，校核时直接比较四家功率之和与 F。任一中心多用 1 kW，其余中心合计可用余量就减少 1 kW。')
para('先让两套轨迹分别在前 7 天和 32 天不限电、本地执行、不主动移峰。合并五种子逐时平均功率，按 P90、P65、P40 冻结宽松、中等、紧张档。原始档仅保留原网络约束。')
head('档位和实际约束强度   /   S4 留出期')
rows=[]
for d,name in zip(ds,['Kestrel','Alibaba']):
    for tier,cn in zip(tiers,zh):
        v=h.query('dataset==@d and tier==@tier and method=="S4"').mean(numeric_only=True)
        cal=rd('calibration').query('dataset==@d and tier==@tier')
        rows.append([name+' · '+cn,val(v.F_MW,8) if len(cal) else '—',val(cal.expected_pct.iloc[0]) if len(cal) else '—',
                     val(v.hit_pct) if len(cal) else '—',val(v.binding_pct),val(v.coverage,3),val(v.profit)])
table(['轨迹与容量','F（MW）','参考超限 %','计划超限 %','受阻时长 %','覆盖率 %','利润 AUD'],rows,[91,87,69,70,72,65,80],em=(2,6),sz=9,hgt=21.7)
note('参考超限只统计校准期无约束参考功率大于 F 的小时。计划超限只看新增线路。受阻时长按实际事件计算，要求有 GPU 和 CPU 可用、队首已就绪，且新增一张忙卡会超限。')
panel('校准比例与实际受阻比例相差很大','Kestrel 中等档的参考超限比例为 35%，留出期受阻时长占 84.58%。前几天负荷代表性有限，连续长作业和积压会把一次容量紧张延续到后续时段。没有为贴合参考比例调整容量。',True)
note('全窗 Kestrel 为 107 张卡，四中心满载 0.08466455 MW。Alibaba 为 25 张卡，满载 0.01232005 MW。设备功耗没有额外放大。')
end('network_audit.md    ·    results/calibration.csv    ·    *_reference.csv    ·    results/holdout.csv')
page(5,'电价与功率','容量价格从哪里来？','节点电价由 NSW1 历史基价、模拟配电网的协调价格和公共容量附加价组成。固定价组只使用历史基价。各组都必须遵守同一物理限额。')
figure('kestrel_daily')
figure('alibaba_daily')
para('系统对需要移出的意向负荷求最小延期成本。日前容量附加价等于放宽 1 MWh 限额可节省的边际成本。供应充足时附加价为零。其余时段由已申报负荷、上限及延期成本共同决定。')
note('图中为完整窗口五种子日均值，灰区为校准期。附加价在用电确认前进入移峰和交易决策，按实际用电收费。实际用电即使低于上限，也可能支付先前确定的日前容量价。')
end('figures/*_daily.png    ·    results/*/*/*/S4/hourly.npz    ·    MODEL.md')
page(6,'交易流向','平均值掩盖了哪些经营差异？','整单移出后，客户收入和违约责任留在原签约中心。执行中心按实际卡时收取交易款并支付执行电费。买入和卖出内部资金全额抵消。')
head('留出期中等档   /   S4 每中心账本')
rows=[]
for d,name in zip(ds,['Kestrel','Alibaba']):
    for dc in range(1,5):
        z=ctr.query('dataset==@d and tier=="medium" and dc==@dc')
        a=z[z.method=='S4'].mean(numeric_only=True);b=z[z.method=='S3'].mean(numeric_only=True)
        rows.append([name+' · DC'+str(dc),val(a.buy_h),val(a.sell_h),val(a.electricity),val(a.fines),val(a.profit),signed(a.profit-b.profit)])
table(['原始中心','买入 h','卖出 h','电费','罚金','利润','较 S3 变化'],rows,[94,57,61,75,78,83,70],em=(0,7),sz=9,hgt=21)
note('买卖量为 GPU·h，金额为 AUD。表中五种子平均，工作簿另列标准差、逐中心配对区间、采购与出售金额。')
para('Alibaba 中仅 DC4 开放交易后平均利润增加 253.41 AUD，另三家下降。Kestrel 中 DC1、DC2、DC4 平均改善，DC3 减少 57.03 AUD。非对称订单归属使买卖方向偏斜，DC2 和 DC3 都发生过买入和卖出。')
figure('alibaba_trade')
note('上图展示包含校准期的全窗口，用于追溯原始规模的交易方向，数值与上方留出期不同。两套数据的单独交易矩阵、四中心功率图和营业利润图均见 figures/。')
end('center_results.xlsx    ·    results/holdout_centers.csv    ·    figures/alibaba_trade.png')
page(7,'反事实诊断   /   双向传导','没有直接交易时，对手仍能影响自己','依次让四家中心担任观察者。每组从相同资源、合同、订单和初始状态开始，完整执行留出期。干预项只用于离线诊断，原方法在主实验中自主决策。')
head('从算力交易到电网，再到观察中心')
para('把观察者可交易额度设为零，保留移峰能力。其他三家仍可互相交易。改变它们的卖方保留价或可售数量，检查没有直接买卖的观察者是否受到影响。')
rows=[]
for d,name in zip(ds,['Kestrel','Alibaba']):
    for c,desc in [('ask','提价'),('volume','减量')]:
        r=rd('isolated').query('dataset==@d and scenario==@c').iloc[0]
        rows.append([name+' · '+desc,val(r.price_mae),val(1000*r.available_mae,3),val(r.blocked_l1),signed(r.delta_profit),val(r.abs_profit)])
table(['S4 · 对手行为','电价差','余量差 kW','阻塞差 h','平均利润差','利润差绝对值'],rows,[100,71,80,73,95,96],hgt=22)
note('对手提价为每卡时加 0.25 AUD，减量为可售量减半。电价与当期可用容量为逐时平均绝对差，阻塞为逐时绝对差之和。电价单位 AUD/MWh。每行汇总 4 家观察者 × 5 个种子。')
head('从对手的用电安排到自己的报价与成交')
rows=[]
for d,name in zip(ds,['Kestrel','Alibaba']):
    for c,desc in [('cheap','低价限制'),('timing','不移峰')]:
        r=rd('response').query('dataset==@d and method=="S4" and scenario==@c').iloc[0]
        rows.append([name+' · '+desc,val(r.offer_mae,5),val(r.agreement_l1),val(r.changed_trade_h),val(r.delay_l1),val(r.blocked_l1)])
table(['S4 · 对手行为','报价差','计划交易差','实际买卖差','主动移峰差','被动阻塞差'],rows,[115,73,77,80,80,80],hgt=22)
note('低价限制指禁止对手把工作主动移入预测电价最低四分位的后一个时段。不移峰关闭所有主动延期。报价为本地边际估值绝对差均值（AUD/卡时），交易和移峰为 GPU·h，阻塞为小时。')
panel('主动调整与被动等待可以同时发生','S4 允许观察者保留原有交易和移峰能力。对手停止移峰后，两个数据集的 20 组对照中都出现了主动移峰量变化，也都出现了因共享容量不足而等待的变化。两项分别按计划和实际事件记录。')
end('game_diagnostics.xlsx    ·    results/isolated.csv    ·    results/response.csv    ·    results/game_deltas.csv')
page(8,'反事实诊断   /   决策反转','原来收益最高的动作，还能保持领先吗？','贸易额度取 0%、50%、100%，与允许或关闭移峰组合成六个候选。NDANE 只比较两个移峰选项。每次选择依据完整回放后的收益，仅用于诊断，在线决策看不到这些结果。')
head('改变对手后的严格反转比例与损失')
rows=[]
for d,name in zip(ds,['Kestrel','Alibaba']):
    for mth in ['S2','S4','ND']:
        z=rev.query('dataset==@d and method==@mth').set_index('scenario')
        r=rd('action_thresholds').query('dataset==@d and method==@mth and menu=="all"').iloc[0]
        rows.append([name+' · '+mth,*[str(int(z.loc[k,'rate']))+'%' if k in z.index else '—' for k in ['ask','volume','cheap','timing']],
                    f'{int(r.over_001)} / {int(r.observations)}',val(r.mean_regret)])
table(['数据与方法','提价','减量','低价限制','不移峰','反转 / 对照','平均损失 AUD'],rows,[97,48,47,68,65,90,95],em=(1,4),hgt=22.5)
note('每个干预 20 组。利润距最高值不超过 0.01 AUD 视作并列。干预前后最优集合无交集才计反转。损失为新最优利润减沿用原最优集合中表现最好的动作的利润，含零损失对照。')
para('把损失门槛提高到 10 AUD 后，S4 的 Kestrel 和 Alibaba 分别仍有 40/80 和 47/80 组超过门槛。仅允许改变交易额度、保留原移峰能力时，严格反转分别为 40/80 和 28/80。')
head('一个可核查的反转案例')
para('Kestrel 的 DC4 按五个种子的平均收益选动作。对手采用原规则时，开放全部额度并允许移峰最优，平均利润 −2,211.55 AUD。对手可售量减半后，沿用该动作得到 −2,227.84 AUD，开放一半并保持移峰得到 −2,206.30 AUD，差额 21.53 AUD。')
panel('结论边界','反转是有限候选中的事后排序变化。相同订单与中心在多组对照中重复出现，80 组不能作为独立样本做显著性推断。对手减量时，按五种子平均利润选优，S4 分别有 4/4 和 3/4 家中心发生严格反转。')
note('NDANE 的 Kestrel 对照中有部分候选包含未收敛日。剔除这些配对后，低价限制为 7/16，不移峰为 8/16。')
end('results/reversals.csv    ·    mean_best.csv    ·    paired_best.csv    ·    action_thresholds.csv')
page(9,'可靠性与局限','数值收敛、计划可行与实际安全分别核查','在 400 场回放中独立重建 4,522,300 条逐单记录，包含跨组重复。核验任务唯一、单次罚金、交易收支、CPU 和 GPU 容量、跨小时连续性、实际功率、电压及主表。')
head('哪些环节出现过失败？')
table(['核验对象','结果','结论范围'],[
 ['完整窗口','19,200 / 19,200 方法日达阈值','各组均先计划，再校核执行'],
 ['独立留出期','15,299 / 15,300 方法日达阈值','1 个 ND 日保留末轮并标记'],
 ['NDANE 单方偏离','6,900 日中 5 日的残差超过 0.000001 MW','迭代步差不能证明精确均衡'],
 ['最终物理校核','400 场均无实际超限，资金与电量守恒','含纠偏及开工受阻的影响']
],[121,218,176],left=(0,1,2),hgt=24,sz=9.35)
para('种子 104 的留出期第 8 天，NDANE 在 100 轮时的步差为 0.00001208 MW。上限提高到 1,000 轮后，第 189 轮达阈值。每中心全窗利润增加 0.00156 AUD，20 单开工时间变化，按时状态均未改变。')
para('另在对手提价诊断中，原先 23 轮的交易电价迭代有 205 个回放日超时。上限统一增至 80 轮后，这些诊断全部达到阈值。原有失败记录单独保存。')
head('不能从主表直接推断的三件事')
para('第一，数值收敛不等于计划足够。固定已报交易时，中档留出期 S4 分别有 96.15% 和 92.13% 的天，仅靠相邻时段移峰不能消除超限，需要进一步推迟启动。')
para('第二，容量价格取决于延期成本。把该成本系数减半，S4 两组利润变为 −7,263.26 和 −16,155.88 AUD。加倍时 Alibaba 的 635 个方法日有 43 日在 80 轮内未达阈值，增加至 240 轮仍有 1 日未达标。该压力设置不用于排名。')
para('第三，真实观测仅包括任务轨迹及历史小时基价等输入。四家归属、合同、违约条款、共享供电额度和延期成本均为仿真假设。原版两篇论文的完整数值结果没有在这里重新验证。')
panel('保留的模型局限','Kestrel 仅含历史完成作业，Alibaba 长作业按不可中断处理。合同仍可能在硬截止处出现罚金跳变，过期任务仍参与交期优先排队。原始单卡负荷没有人为放大。',True)
verification=R/'repeatability.csv'
if verification.exists():
    rep=rd('repeatability')
    if rep.match.eq(1).all():note(f'独立复跑后，{len(rep):,} 份文件的 SHA-256 均一致。包含 400 份订单账本、400 份逐时日志和 560 份对手回放文件。')
end('results/audit.csv    ·    nd_failure.csv    ·    br_check.csv    ·    sensitivity.csv    ·    sensitivity_retry.csv')
page(10,'附录   /   完整 B75 窗口','与旧实验相同的到达序列和观察长度','本页展示中档容量，使用包含校准期的完整轨迹重新执行。保留全部 9,868 和 14,514 条订单，含 48 小时清尾。该窗口用于回顾性对照，容量效果以第 2 至 4 页的留出期为准。')
for d,name,n,t in zip(ds,names,['9,868','14,514'],[792,3816]):
    head(f'{name}    /    {n} 单，{t:,} 小时')
    tab(m,d)
note('每中心利润为 AUD/窗口，单位成本为 AUD/按时 GPU·h。各列为五种子均值 ± 样本标准差。表中计划越限以 33 条线路小时为分母，包括原系统 32 条支路和新增 1 条公共线路。')
head('从旧架构切换到新架构')
para('旧版 P2P-CSM 接入 30 节点，NDANE 接入 33 节点。新版均在同一 33 节点配电模型运行。同样的交易、供电和队列规则用于同权限比较。原版与新版的总系统峰值背景不同，不能把跨版本峰值降幅归因于方法。')
para('运行入口为 coupled/shared_grid/run.sh。main_results.xlsx 保留四档、两个窗口的配对差异和置信区间。center_results.xlsx 给出分中心账本。game_diagnostics.xlsx 保留全部候选及对手干预。')
panel('实验资料','MODEL.md 说明论文机制、批任务适配和共享供电出清的差别。逐任务、逐小时和迭代记录均位于本次实验的 results 目录，已有项目文件未被覆盖。')
end('results/main.csv    ·    effects.csv    ·    centers.csv    ·    README.md    ·    MODEL.md')
cv.save()
