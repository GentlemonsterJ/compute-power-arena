"""Paired counterfactual comparisons. Only relative to an unchanged focal action."""
from inputs_sg import CFG,ROOT,R,pd,np
from scipy.stats import t
import openpyxl as xl
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter as col
from openpyxl.worksheet.dimensions import ColumnDimension
keys=['dataset','method','dc','seed']
eps=CFG['game']['tolerance_aud']

def changes(d,by):
    records=[]
    for k,v in d.groupby(by):
        block=v.pivot(index='action',columns='scenario',values='profit')
        def best(name):return set(block.index[block[name].max()-block[name]<=eps])
        older=best('base')
        for tag in sorted(set(block)-{'base'}):
            newer=best(tag)
            prior=sorted(older,key=lambda a:(-block.loc[a,tag],a))[0]
            loss=block[tag].max()-block.loc[prior,tag]
            ff=v[v.scenario.isin(['base',tag])]
            records.append(dict(**dict(zip(by,k)),scenario=tag,
                old=' / '.join(sorted(older)),new=' / '.join(sorted(newer)),
                strict=int(not (newer & older)),regret=loss if loss>eps else 0.,
                base_opt=block.base.max(),old_now=block.loc[prior,tag],new_opt=block[tag].max(),
                flagged=int(ff.failed_days.max()>0)))
    return pd.DataFrame(records)

def analyse():
    d=pd.read_csv(R/'game_raw.csv')
    k=keys+['action']
    assert not d.duplicated(k+['scenario']).any()
    control=d[d.scenario=='base'].set_index(k)
    v=d[d.scenario!='base'].set_index(k).copy()
    for c in ['profit','buy_h','sell_h','electricity','fines','sold','purchased','customer','transfer']:
        v['delta_'+c]=v[c].to_numpy()-control[c].reindex(v.index).to_numpy()
    np.testing.assert_allclose(v.delta_electricity,-v.price_bill-v.use_bill,atol=1e-7)
    np.testing.assert_allclose(v.delta_customer,0.,atol=1e-7)
    v['changed_trade_h']=abs(v.delta_buy_h)+abs(v.delta_sell_h)
    v['abs_profit']=abs(v.delta_profit)
    v['changed_offer']=(v.offer_mae>1e-7).astype(int)
    v['changed_agreement']=(v.agreement_l1>1e-3).astype(int)
    v['active_move']=(v.delay_l1>1e-3).astype(int)
    v['passive_wait']=(v.blocked_l1>1e-5).astype(int)
    v=v.reset_index()
    b=changes(d,keys)
    by=keys[:-1]
    means=d.groupby(by+['action','scenario'],as_index=False).agg(profit=('profit','mean'),sd=('profit','std'),failed_days=('failed_days','sum'))
    means['low']=means.profit-t.ppf(.975,len(CFG['seeds'])-1)*means.sd/np.sqrt(len(CFG['seeds']))
    means['high']=2*means.profit-means.low
    em=changes(means,by)
    pivot=b.sort_values('regret',ascending=False)
    summary=[]
    for k,z in b.groupby(['dataset','method','scenario']):
        ok=z[z.flagged==0]
        clean=em[(em.dataset==k[0])&(em.method==k[1])&(em.scenario==k[2])]
        summary.append(dict(dataset=k[0],method=k[1],scenario=k[2],pairs=len(z),reversals=z.strict.sum(),
            rate=100*z.strict.mean(),mean_loss=z.regret.mean(),max_loss=z.regret.max(),mean_flips=clean.strict.sum(),
            clean_n=len(ok),clean_reversals=ok.strict.sum()))
    summary=pd.DataFrame(summary)
    # Evaluate responses under the original adaptions and under a no-own-trade control.
    interest=v[((v.method!='ND')&(v.action=='A100_T1'))|((v.method=='ND')&(v.action=='A0_T1'))]
    iso=v[(v.method=='S4')&(v.action=='A0_T1')&v.scenario.isin(['ask','volume'])]
    assert (iso.buy_h==0).all() and (iso.sell_h==0).all() and (iso.changed_trade_h==0).all()
    def agg(z):
        return z.groupby(['dataset','method','scenario'],as_index=False)[['delta_profit','abs_profit','changed_trade_h',
           'delta_buy_h','delta_sell_h','price_mae','available_mae','price_bill','use_bill','delay_l1','blocked_l1',
           'loadplan_mae','low_rivals_l1','offer_mae','agreement_l1','active_move','passive_wait','changed_offer',
           'changed_agreement','changed_location_pct','changed_start_pct','failed_days']].mean()
    display=[('reversals',summary),('mean_best',em),('paired_best',pivot),('response',agg(interest)),
             ('isolated',agg(iso)),('grid_only',iso),('profit_by_action',means),('game_deltas',v),('game_raw',d)]
    for key,df in display[:-1]:df.to_csv(R/(key+'.csv'),index=False)
    return display

def workbook(tabs):
    wb=xl.Workbook()
    ws=wb.active;ws.title='阅读说明'
    ws.column_dimensions['A'].width=24;ws.column_dimensions['B'].width=110
    notes=[
      ('算电竞合机制检验','统一 IEEE 33 扩展网络，中等档，校准后独立窗口。模拟收益均为 AUD/中心/窗口，未修改基线策略。'),
      ('回放边界','每个种子轮换观察四家中心。各候选从同一初始状态重跑完整订单序列。后续队列和电价因行为内生变化。ND 不设买卖。'),
      ('方法','S2 双边、固定价格。S4 双边、价格反馈。ND 本地 NDANE。S2、S4 的卖方报价干预和所有动作菜单仅用于离线诊断。'),
      ('观察中心动作','A0 / A50 / A100 代表开放 0% / 50% / 100% 原双边额度。T1 允许原有移峰，T0 禁用主动移峰。ND 仅两种 T。'),
      ('对手情景','base 沿用默认规则。ask 将其他中心卖方保留价提高 0.25 AUD/卡时。volume 将其可售量减半。'),
      ('电力干预','cheap 禁止把工作移入预测低价四分位内的后一个时段。timing 关闭对手所有主动移峰。两者不强制改变订单或用电。'),
      ('变化定义','逐种子在同一观察者和对手情景下取利润最大集合。0.01 AUD 内视作并列。两集合无交集记为严格反转。'),
      ('收益损失','各旧最优动作中按变化后表现最好的一个与新最优的差，差额不超过 0.01 记零。mean_flips 另用五种子均值选优，每组分母为 4。'),
      ('收敛','flagged 表示该对照至少一个候选含未达迭代阈值的天。汇总同时列出排除相应组的结果。第 8 天失败诊断见 nd_failure.csv。'),
      ('响应与归因','响应页固定原始观察者策略。隔离页把观察中心交易额度设零，其他中心仍可互相交易，观察电网与供电优先权的传导。'),
      ('金额分解','price_bill 为电价变化贡献，按新用电计算。use_bill 为用量变化贡献，按旧价计算。两者之和等于电费增量的负数。'),
      ('核算列','_mae 为全时段平均绝对差，_l1 为绝对差之和。电价 AUD/MWh，功率 MW，delay、agreement、交易量为 GPU·h，blocked 为小时。'),
      ('注意','不同种子与中心并非独立样本。反转率为描述性频数。候选集合有限，不推断全局最优。工作表含所有 2,640 次主诊断回放。')]
    for i,(a,b) in enumerate(notes,1):
        ws.append([a,b]);ws.row_dimensions[i].height=42
        for c in ws[i]:
            c.font=Font(name='Microsoft YaHei',bold=c.column==1 or i==1,color='FFFFFF' if i==1 else '16354B',size=11)
            c.fill=PatternFill('solid',fgColor='113D55' if i==1 else 'DFF3EF' if c.column==1 else 'F1F6F9')
            c.alignment=Alignment(vertical='center',wrap_text=True)
    titles=['反转率与损失','五种子均值选优','逐中心配对选优','固定观察者响应','隔离电网传导','隔离逐场','候选利润均值','相对原对手差值','全部回放']
    cn=dict(dataset='数据集',method='方法',scenario='对手干预',dc='中心',seed='种子',old='原最优集合',new='新最优集合',
            pairs='配对数',reversals='严格反转数',rate='反转比例 %',mean_loss='平均损失 AUD',max_loss='最大损失 AUD',
            mean_flips='按五种子均值反转中心数',clean_n='全收敛配对数',clean_reversals='全收敛反转数',action='观察者动作',
            flagged='含未收敛日',strict='严格反转',regret='收益损失 AUD',base_opt='原最优利润',old_now='沿用原策略利润',new_opt='新最优利润',
            delta_profit='利润变化 AUD',abs_profit='利润变化绝对值',changed_trade_h='买卖量绝对变化 GPU·h',delta_buy_h='买入变化 GPU·h',
            delta_sell_h='卖出变化 GPU·h',price_mae='电价平均绝对差 AUD/MWh',available_mae='可用容量平均绝对差 MW',
            delay_l1='主动移峰差 GPU·h',blocked_l1='被动阻塞差 h',offer_mae='报价平均绝对差 AUD/卡时',
            agreement_l1='交易计划差 GPU·h',profit='利润 AUD',sd='标准差',low='95% 下界',high='95% 上界',failed_days='未收敛天数')
    for (tag,df),title in zip(tabs,titles):
        w=wb.create_sheet(title);w.freeze_panes='D2';w.sheet_view.showGridLines=False
        w.append([cn.get(k,k) for k in df.columns]);w.row_dimensions[1].height=42
        for i,k in enumerate(df,1):
            w.column_dimensions[col(i)].width=42 if k in ('old','new') else max(13,min(26,len(k)+4))
        for c in w[1]:
            c.fill=PatternFill('solid',fgColor='123449');c.font=Font(name='Microsoft YaHei',bold=True,color='FFFFFF')
            c.alignment=Alignment(vertical='center',wrap_text=True)
        for u,r in enumerate(df.itertuples(index=False,name=None),2):
            w.append(list(r))
            for c in w[u]:
                if u%2==0:c.fill=PatternFill('solid',fgColor='EBF5F5')
                if isinstance(c.value,float):c.number_format='0.00000000' if df.columns[c.column-1].endswith('mae') else '#,##0.0000'
        w.auto_filter.ref=w.dimensions
    name=ROOT/'game_diagnostics.xlsx';wb.save(name)
    book=xl.load_workbook(name,read_only=True)
    assert book[titles[-1]].max_row==1+len(tabs[-1][1])
    book.close()

if __name__=='__main__':
    tabs=analyse()
    print(tabs[0][1].round(3).to_string(index=False))
    workbook(tabs)
