"""Reader-facing exports from the matched summaries. Inputs are never edited."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from .runner import ARCH, HOM

def comparisons(out):
    groups=[]
    for path,share in [(ARCH/'deviation_check/paired_seed.csv','0%'),(out/'response_seed.csv','50%')]:
        z=pd.read_csv(path)
        for opp in ('park','fp'):
            w=z[['window','seed','dc']].copy()
            w['profit_change']=z['delta_profit_vs_'+opp]
            w['fine_change']=z['delta_fines_vs_'+opp]
            w['power_change']=z['delta_electricity_vs_'+opp]
            w['wins_change']=z.get('delta_public_n_vs_'+opp,0.)
            w['margin_change']=z.get('delta_public_margin_vs_'+opp,0.)
            w['revenue_change']=z.get('delta_public_rev_vs_'+opp,0.)
            w['share']=share
            w['opponents']=opp
            groups.append(w)
    z=pd.concat(groups)
    keys=['window','share','opponents','seed']
    x=z.drop(columns=['dc']).groupby(keys).mean().reset_index()
    ds=x.assign(window=x.window.str.split().str[0]).groupby(keys).mean().reset_index()
    both=pd.concat([x,ds])
    both.to_csv(out/'switch_seeds.csv',index=False)
    a=both.drop(columns='seed').groupby(keys[:-1])
    y=a.mean()
    h=a.profit_change.std()*t.ppf(.975,4)/np.sqrt(5)
    y['profit_lo']=y.profit_change-h
    y['profit_hi']=y.profit_change+h
    y.reset_index().to_csv(out/'switch.csv',index=False)
    return y.reset_index()

labels=dict(window='数据窗口',seed='种子',arm='报价方法',profit_old='原利润',profit='本次利润',dc='中心',
    jobs='总到达',coverage_old='原覆盖率 %',coverage='覆盖率 %',gpu_util_old='原利用率 %',gpu_util='利用率 %',
    multi_old_rate='原多方率 %',multi_rate='多方率 %',multi='多方报价单',multi_old='原多方单',
    public_n='公共到达',public_reg='有报名',public_multi='多方公共单',public_4='四家报价',awarded='公共成交',
    rejected='公共流标',public_on='按期公共单',public_rev='公共收入',public_fine='公共罚金',public_electricity='公共增量电费',
    public_margin='公共直接收益',local_rev='本地合同收入',public_pct_receipts='公共占客户收入 %',unit_award='成交单价',budget_unit_signed='原预算单价',
    public_positive='直接盈利单',no_screen='全员初筛放弃',quota_or_reserve='预留或额度拦截',above_budget='超预算',
    trades='中心间交易量',service='中心间执行费',delivery_cost='单位按时交付成本',planned_overload='计划越限率 %',
    peak='系统峰值 MW',unsigned_per_dc='每家流标预算',discount_per_dc='每家降价额',other_savings='每家成本节省',
    delta_profit='利润变化',share='公共比例',opponents='另三家报价',profit_change='换FP利润差',wins_change='公共中标数差',
    fine_change='总罚金差',power_change='电费差',margin_change='公共直接收益差',revenue_change='公共收入差',
    profit_lo='利润差95%下界',profit_hi='利润差95%上界',level='层级',n='对照组数',flip_0='策略反转',
    flip_1='两边差超1',flip_5='两边差超5',flip_10='两边差超10',fp_better_both='两边FP较高',park_better_both='两边Park较高',
    mean_value='事后对手信息价值',median_max_gap='较大差额的中位数',wins='公共成交',contested='多方成交',
    tied_pct='最低同价占成交 %',zero_pct='零价占成交 %',positive='多方盈利单',unique_low='多方未平局',
    positive_no_tie='多方未平局盈利单',ceiling_loss_pct='提至上限仍无利 %',below_energy_pct='收入低于电费 %',
    fines='罚金',sold='承接款',bought='外包支出',transfer='传输费',auction='询价费',electricity='电费',local_n='本地单',
    metric='评价指标',mean='均值',sd='标准差',lo='95%下界',hi='95%上界',profit_total='四家总利润')
def shown(df,keys):
    sub=df[keys.split()].copy() if keys else df.copy()
    if 'arm'in sub:sub.arm=sub.arm.replace({'park':'Park','ewa':'EWA','fp':'FP'})
    if 'metric' in sub:sub.metric=sub.metric.replace(labels)
    return sub.rename(columns=labels)

def save(root):
    out=root/'summary'
    sw=comparisons(out)
    def read(n):return pd.read_csv(out/(n+'.csv'))
    z=read('by_method')
    names=['Kestrel','Alibaba']
    base=z.set_index(['window','arm']).loc[[(d,m) for d in names for m in HOM]].reset_index()
    game=read('game').query('level=="seed"')
    dc=read('by_center')
    rows=[('两周等权',base,'window arm profit_old profit delta_profit multi_old_rate multi_rate coverage_old coverage gpu_util_old gpu_util public_pct_receipts delivery_cost peak planned_overload'),
          ('窗口对照',z,'window arm jobs profit_old profit coverage_old coverage gpu_util_old gpu_util multi_old multi trades'),
          ('公共单漏斗',z,'window arm public_n public_reg public_multi public_4 awarded rejected public_on public_positive no_screen quota_or_reserve above_budget'),
          ('收入拆解',z,'window arm local_rev public_rev public_fine public_electricity public_margin budget_unit_signed unit_award public_pct_receipts unsigned_per_dc discount_per_dc other_savings delta_profit'),
          ('换报价方法',sw,None),('对手切换',game,None),
          ('有效竞争',read('awards'),'window arm wins contested tied_pct zero_pct positive unique_low positive_no_tie below_energy_pct ceiling_loss_pct'),
          ('逐中心',dc,'window arm dc local_n public_n local_rev public_rev public_fine public_electricity public_margin sold bought transfer auction fines electricity gpu_util profit_old profit delta_profit'),
          ('策略配对',read('response_seed'),'window seed dc park_vs_park fp_vs_park park_vs_fp fp_vs_fp delta_profit_vs_park delta_profit_vs_fp flip_5'),
          ('均值和区间',read('uncertainty'),None)]
    doc=root/'实验对照.xlsx'
    with pd.ExcelWriter(doc,engine='openpyxl') as writer:
        for name,frame,cols in rows:
            frame=shown(frame,cols)
            if name=='逐中心':frame=frame.rename(columns={'公共到达':'本站公共中标'})
            frame.to_excel(writer,sheet_name=name,index=False)
            ws=writer.sheets[name];ws.freeze_panes='C2';ws.auto_filter.ref=ws.dimensions
            ws.sheet_view.showGridLines=False;ws.row_dimensions[1].height=30
            for i,header in enumerate(frame.columns,1):
                ws.column_dimensions[get_column_letter(i)].width=max(15,len(header)*1.75+4,35 if header=='评价指标' else 0)
                top=ws.cell(1,i);top.fill=PatternFill('solid',fgColor='16445B')
                top.font=Font(color='FFFFFF',bold=True);top.alignment=Alignment(horizontal='center')
            for j,row in enumerate(ws.iter_rows(min_row=2),2):
                for cell in row:
                    if isinstance(cell.value,float):cell.number_format='#,##0.0000;[Red]-#,##0.0000;0'
                    if j%2==0:cell.fill=PatternFill('solid',fgColor='EAF3F4')
    book=load_workbook(doc,read_only=True)
    assert len(book.sheetnames)==len(rows) and book.worksheets[0].max_row==7
    book.close()
    for font in (Path(__file__).resolve().parents[2]/'shared_grid'/'fonts').glob('noto*.ttf'):
        font_manager.fontManager.addfont(str(font))
    mpl.rcParams.update({'font.family':['Noto Sans SC','DejaVu Sans'],'axes.unicode_minus':False,'font.size':11})
    fig,axes=plt.subplots(2,2,figsize=(13.6,8.4))
    fig.subplots_adjust(left=.095,right=.96,bottom=.13,top=.827,wspace=.25,hspace=.48)
    fig.text(.034,.94,'一半订单开放竞标后，竞争和利润怎么变了？',fontsize=21,weight='bold',color='#173550')
    fig.text(.035,.889,'D 组  /  GPU 均分  /  四家使用同一报价方法  /  两个窗口等权  /  五个配对种子',color='#465d71',fontsize=12)
    for i,name in enumerate(names):
        sub=base[base.window==name]
        for j,(old,new,title) in enumerate([('multi_old_rate','multi_rate','至少两家报价的订单占比（%）'),('profit_old','profit','每家周均利润（AUD）')]):
            ax=axes[i,j]; idx=np.arange(3)
            for offset,col,color,label in [(-.18,old,'#9eb4c8','全本地签约'),(.18,new,'#077e79','一半公开竞标')]:
                b=ax.bar(idx+offset,sub[col],width=.34,color=color,label=label)
                ax.bar_label(b,fmt='%.2f' if j==0 else '%.1f',fontsize=10,padding=3)
            ax.set_title(name+'  ·  '+title,loc='left',fontsize=13,pad=10,weight='bold',color='#173550')
            ax.set_xticks(idx,['Park','EWA','FP'])
            ax.set_ylim(0,max(sub[old].max(),sub[new].max())*1.23)
            ax.set_axisbelow(True);ax.grid(axis='y',color='#dfebef')
            ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=5,colors='#345069')
    fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=2,loc='upper right',bbox_to_anchor=(.97,.97),frameon=False)
    fig.text(.035,.036,'多方报价含公共竞标和本地外包，分母为全部到达订单。公共客户按中标价付款，流标不产生合同收入，仍计入覆盖率分母。',color='#465d71',fontsize=10.5)
    fig.savefig(root/'overview.png',dpi=155,facecolor='white')
    plt.close(fig)
    print(sw[sw.window.isin(names)].round(3).to_string(index=False))
if __name__=='__main__':save(Path(sys.argv[1]))
