"""Build a compact workbook and a paired-effect chart from the audit, without replay."""
import pandas as pd, numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import openpyxl
ROOT=Path(__file__).resolve().parent
def load(k):return pd.read_csv(ROOT/'results'/f'{k}.csv')
arms={'model':'使用全部成交价','own':'仅用自身中标价','prior':'不使用成交价历史','flat30':'固定 0.30','park':'Park','fp':'FP','ewa':'EWA'}
w=['Kestrel W1','Kestrel W2','Alibaba W1','Alibaba W2']
cn=dict(window='数据窗口',method='报价方法',versus='对照方法',profit='经营利润',public_margin='公共订单直接贡献',public_rev='公共订单收入',public_fine='公共订单罚金',public_electricity='公共订单直接电费',local_fine='本地罚金',other_net='其余业务净额',other_electricity='其余电费',other_cost='传输及询价费',electricity='全部电费',local_rev='本地收入',peer_net='代工净收款含赔付',fines='罚金',rival_profit='其余三家平均利润',quotes='报价次数',wins='获单数',sys_multi_pct='公共多报价率 %',sys_coverage='按时工作量覆盖率 %',sys_ontime='按时完成率 %',sys_peak='系统峰值 MW',sys_gpu_util='GPU 利用率 %',sys_unit_cost='单位按时交付成本',sys_overload='计划越限率 %',seed='种子',target='观察中心',win_pct='条件中标率 %',mean_bid='平均报价',metric='指标',mean='配对差值',low='区间下界',high='区间上界',positive='正差种子数',negative='负差种子数',equal='无差种子数',count='投标样本数',changed_pct='改价 %',prob_changed_pct='中标概率改变 %',better_pct='预计贡献提高 %',worse_pct='预计贡献降低 %',expensive_pct='预计差额绝对值达 0.10 %',mean_gain_per_bid='单笔预计贡献差')
def local(x,cols=None):
    z=x[cols.split()].copy() if cols else x.copy()
    for col in ('method','versus'):
        if col in z:z[col]=z[col].map(arms)
    if 'metric' in z:z.metric=z.metric.map(cn)
    return z.rename(columns=cn)
means,ci,steps,seeds,paths=[load(k) for k in ('means','paired_ci','one_step','seeds','paths')]
pivot=means.pivot(index='method',columns='window',values='profit').loc[list(arms),w].reset_index()
idx=['window','method']
dc=paths.groupby(idx+['target']).mean(numeric_only=True).reset_index()
focus='profit wins quotes public_margin other_net public_rev public_fine public_electricity local_fine peer_net electricity'
tables={
 '利润对照':(local(pivot),'单位为每个观察中心的澳元。按四个中心轮换、五个种子等权平均。四个窗口分开比较。'),
 '历史价格的作用':(local(ci[ci.metric.eq('profit')].drop(columns='metric')),'差值为使用全部成交价减去对照。95% 配对区间只反映五个随机种子。'),
 '单笔报价复核':(local(steps,'window versus count changed_pct prob_changed_pct better_pct worse_pct expensive_pct mean_gain_per_bid'),'相同决策前状态下换价。固定其他有效标并对抽签取期望。最后一列为每笔报价的预计贡献差，单位澳元。'),
 '观察中心账本':(local(means,'window method '+focus+' local_rev other_electricity other_cost mean_bid win_pct'),'经营利润为公共订单直接贡献加其余业务净额。收单 168 小时，含 192 小时清尾。各比率按路径计算，空分母记 NA。'),
 '全市场':(local(means,'window method sys_coverage sys_ontime sys_gpu_util sys_multi_pct sys_peak sys_unit_cost sys_overload rival_profit'),'每次仅替换一个观察中心。表中系统指标覆盖四家，其他三家使用 Park、FP、EWA。单位成本为澳元每按时交付卡时。'),
 '分中心':(local(dc,'window method target '+focus),'同一中心作为观察对象时的五种子均值。中心编号从 1 开始。'),
 '分种子':(local(seeds,'window method seed '+focus),'每行是该种子下四个轮换位置的均值。'),
 '逐次回放':(local(paths,'window method seed target '+focus+' sys_gpu_util sys_coverage sys_multi_pct'),'共 560 条完整回放。每个位置固定对手类型，允许对手根据自己的资源独立响应。'),
 '配对明细':(local(ci),'金额单位为澳元，率的差值为百分点。按同一数据窗口、种子和中心配对。正负表示数值方向。')}
labels={'win':'中标','loss':'报价未中','absent':'未报价'}
matched=load('overlap')
for k in ['model','own']:matched[k]=matched[k].map(labels)
matched.columns=['数据窗口','完整组成交情况','仅自身组成交情况','订单数','公共直接贡献差','客户付款差']
missed=load('missed')
missed.reason_model=missed.reason_model.map({'no_slot':'没有合格时段','reserve_or_quota':'预留或额度限制'})
missed.columns=['数据窗口','未报价原因','订单数','对照组公共直接贡献']
tables['同一订单两组结果']=(matched,'全部成交价减仅自身中标价，按原始订单编号配对。只列至少一组实际投标的订单。金额单位澳元。')
tables['仅自身组中标但完整组未报价']=(missed,'按完整组准入日志归因。金额取仅自身组实际公共直接贡献，不能直接视为另一组本来能赚到的金额。')
out=ROOT/'实验A_报价对照.xlsx' 
with pd.ExcelWriter(out,engine='xlsxwriter') as writer:
    book=writer.book
    banner=book.add_format({'font_color':'#1A4565','bold':True,'font_size':11,'valign':'vcenter','text_wrap':True,'bg_color':'#EAF2F7','indent':1})
    head=book.add_format({'font_color':'white','bold':True,'bg_color':'#255676','valign':'vcenter','align':'center'})
    for name,(x,desc) in tables.items():
        sh=book.add_worksheet(name)
        sh.hide_gridlines(2);sh.freeze_panes(2,2)
        sh.merge_range(0,0,0,len(x.columns)-1,desc,banner)
        sh.set_row(0,39);sh.set_row(1,25)
        sh.write_row(1,0,x.columns.tolist(),head)
        for k,c in enumerate(x.columns):
            sh.set_column(k,k,max(20 if k<2 else 14,len(c)*2.1+4,23 if c=='指标' else 0))
        sh.autofilter(1,0,len(x)+1,len(x.columns)-1)
        formats={}
        for r,values in enumerate(x.itertuples(index=False,name=None)):
            for k,v in enumerate(values):
                c=x.columns[k]
                fmt='0' if c in ('投标样本数','种子','观察中心','正差种子数','负差种子数','无差种子数') else ('0.0000' if c in ('平均报价','单位按时交付成本','单笔预计贡献差') else '#,##0.00;[Red](#,##0.00);0.00')
                key=(r%2,fmt)
                if key not in formats:formats[key]=book.add_format({'num_format':fmt,'font_size':10,'bg_color':'#F1F6FA' if r%2 else '#FFFFFF','font_color':'#1E3443','valign':'vcenter'})
                sh.write(r+2,k,v if pd.notna(v) else 'NA',formats[key])
wb=openpyxl.load_workbook(out,read_only=True)
assert len(wb.sheetnames)==11 and wb['逐次回放'].max_row==562 and abs(wb['利润对照']['B3'].value-pivot.iloc[0,1])<1e-7
wb.close()
from matplotlib import font_manager
for font in (ROOT.parent/'shared_grid/fonts').glob('noto*.ttf'):
    font_manager.fontManager.addfont(str(font))
plt.rcParams.update({'font.family':'Noto Sans SC','axes.unicode_minus':False,'font.size':10,'pdf.fonttype':42})
fig,axes=plt.subplots(1,2,figsize=(9.75,3.25),layout='constrained')
for ax,name in zip(axes,['Kestrel','Alibaba']):
    sub=ci[(ci.metric=='profit')&ci.window.str.startswith(name)&ci.versus.eq('own')].sort_values('window')
    ax.axvline(0,color='#647889',lw=1,ls='--')
    for i,(_,r) in enumerate(sub.iterrows()):
        c=['#2672B0','#CD5B12'][i]
        y=1-i
        ax.plot([r.low,r.high],[y,y],color=c,lw=1.7)
        ax.scatter([r.low,r.high],[y,y],color=c,marker='|',s=70)
        ax.scatter(r['mean'],y,color='white',edgecolor=c,s=49,lw=1.8,zorder=4)
        ax.annotate(f"{r['mean']:+.2f}" if r['mean'] else "0.00",(r['mean'],y),xytext=(0,10),textcoords='offset points',ha='center',color=c,fontsize=11)
    ax.set_yticks([1,0],['W1','W2']);ax.set_ylim(-.6,1.6)
    ax.set_title(name,fontsize=12,loc='left',fontweight='bold')
    ax.set_xlabel('观察中心利润差（澳元）')
    ax.xaxis.set_major_locator(MaxNLocator(5));ax.margins(x=.2)
    ax.spines[['right','top','left']].set_visible(False);ax.tick_params(axis='y',length=0)
    ax.grid(axis='x',alpha=.15)
fig.suptitle('使用全部成交价与仅用自身中标价的利润差及 95% 配对区间',fontsize=13)
fig.savefig(ROOT/'历史成交价的利润影响.png',dpi=210)
fig.savefig(ROOT/'历史成交价的利润影响.pdf')
