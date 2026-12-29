"""Produce audit-friendly CSV, Excel, charts and a self-contained HTML report."""
import base64,json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import markdown
from plot_v3 import setup
from evaluate import ARMS,ROOT,OUT,FEATURES
def get(name):return pd.read_csv(OUT/(name+'.csv'))
NAMES={'kestrel':'Kestrel','alibaba':'Alibaba'}
def small(df,cols,tags=None):
    z=df[df.arm.isin(tags)].copy() if tags else df.copy()
    if tags:z['arm']=pd.Categorical(z.arm,tags,ordered=True)
    z['dataset']=pd.Categorical(z.dataset,['kestrel','alibaba'],ordered=True)
    z=z.sort_values(['dataset','arm']+(['offset'] if 'offset' in z else []))
    z['dataset']=z.dataset.map(NAMES)
    return z[list(cols)].rename(columns=cols)
def table(df):
    def val(v):
        if pd.isna(v):return 'NA'
        if isinstance(v,(np.floating,float)):return f'{v:.2f}'
        return str(v)
    return '\n'.join(['| '+' | '.join(df.columns)+' |','|'+'---|'*len(df.columns)]+['| '+' | '.join(val(x) for x in row)+' |' for row in df.itertuples(index=False,name=None)])
def plot(m):
    setup()
    fig,axes=plt.subplots(2,3,figsize=(13,7.5))
    fig.subplots_adjust(left=.155,right=.96,top=.812,bottom=.102,hspace=.58,wspace=.32)
    fig.text(.045,.945,'同一批任务分散提交，能增加多少有价值的竞争？',fontsize=18,fontweight='bold')
    fig.text(.045,.89,'每组为两个七天窗口和五个种子的均值。接单期 168 小时，覆盖率分母为各组保留的真实卡时。',fontsize=10.5)
    pal=['#657b8c','#176878','#bb6738','#078565']
    tags=list('ABCD')
    for i,ds in enumerate(NAMES):
        part=m[m.dataset==ds].set_index('arm').loc[tags]
        for j,(f,title) in enumerate([('joint','有效竞争订单（笔 / 周）'),('opportunity_hours','出现有效竞争的小时数'),('ontime_work_pct','按时工作量覆盖率（%）')]):
            a=axes[i,j];v=part[f].to_numpy()
            a.barh(range(4),v,color=pal,height=.56)
            a.invert_yaxis();a.set_title(title,loc='left',fontsize=11,pad=9,weight='bold')
            if j==0:
                a.set_yticks(range(4),labels=['A  原时序全量','B  只打散','C  只筛选','D  打散和筛选'])
                a.text(-.47,1.185,NAMES[ds],transform=a.transAxes,color='#164158',size=12,fontweight='bold')
            else:a.set_yticks(range(4),labels=tags)
            upper=max(1.,v.max())
            a.set_xlim(0,upper*1.29);a.set_axisbelow(True)
            a.tick_params(length=0,labelsize=9,pad=6);a.grid(axis='x',alpha=.15)
            for n,z in enumerate(v):a.text(z+.03*upper,n,f'{z:.1f}',va='center',fontsize=10)
    fig.text(.04,.028,'有效竞争要求有卖方在报价中面临收益取舍，且有至少两份预计按时、比本地执行划算的报价。各小图横轴独立。',size=9)
    fig.savefig(OUT/'main.png',dpi=155)
    plt.close(fig)
def read_tables():
    m=get('means'); w=get('windows');p=get('paired'); site=get('center_means')
    labels=dict(dataset='数据',arm='组别')
    main=small(m,dict(**labels,jobs='单数',peak_orders='峰值单/小时',trade_multi_n='多报价',joint='有效竞争',opportunity_hours='竞争小时',joint_ontime='有效且按时',trade_deal_n='成交',trade_ontime_n='按时外包'),list('ABCD'))
    base=small(m,dict(**labels,kept_work_pct='保留卡时 %',offered_pct='到达负载 %',active_utilization='利用率 %',ontime_work_pct='按时卡时 %',original_ontime_pct='按时卡时占原全集 %',ontime_h='按时卡时',unstarted_n='未启动',site_profit_per_ref_h='总利润/保留卡时'),list('ABCD'))
    sensitive=small(m,dict(**labels,jobs='单数',trade_call_n='询价',joint='有效竞争',positive_joined_per_1k='每千单有效竞争',opportunity_hours='竞争小时',trade_ontime_n='按时外包',ontime_work_pct='按时卡时 %'),list('BEFDGJ'))
    center=small(site,dict(**labels,dc='中心',owned='签约',outgoing='委托',incoming='承接',flips_by_hour='买卖切换次数',sold='承接收入',bought='委托费',energy_cost='电费',fines='罚金',profit='利润'),list('ABCDKL'))
    rotation=small(m,dict(**labels,actual_split_pct='忙闲互补小时 %',dual_role='双角色中心数',role_switch='净买卖切换中心数',repeated_pairs='重复交手中心对',joint='有效竞争',opportunity_hours='竞争小时',loss_gt_ten='受对手调价影响',ontime_work_pct='按时卡时 %'),list('ABKCDL'))
    pressure=small(w,dict(**labels,offset='起点 h',total_gpu='卡数',offered_pct='到达负载 %',active_utilization='利用率 %',joint='有效竞争',positive_joined_per_1k='每千单有效竞争',trade_deal_n='成交',ontime_work_pct='按时卡时 %'),list('BIDH'))
    short=small(w,dict(**labels,offset='起点 h',jobs='单数',peak_orders='峰值单/小时',work_cv='提交卡时变异系数',joint='有效竞争',opportunity_hours='竞争小时',trade_ontime_n='按时外包',ontime_work_pct='按时卡时 %'),list('ABCD'))
    game=small(m,dict(**labels,trade_call_n='询价',trade_multi_n='多报价',ten_n='有价格竞争',meeting='两份合格',joint='有效竞争',actual_winner_flip='邻档换赢家',bid_to_bid='最优报价变化',loss_gt_ten='损失超0.10'),list(ARMS))
    cols={'joint':'有效竞争单','opportunity_hours':'竞争小时','trade_deal_n':'成交单','trade_ontime_n':'按时外包单','ontime_work_pct':'按时卡时百分点','original_ontime_pct':'原全集口径百分点'}
    def diffs(pairs):
        tab=[]
        for a,b in pairs:
            for f,label in cols.items():
                row={'比较':f'{a} − {b}','指标':label}
                for ds,title in NAMES.items():
                    x=p[(p.dataset==ds)&(p.arm==a)&(p.ref==b)&(p.metric==f)].iloc[0]
                    row[title]=f"{x.delta:+.2f} [{x.lo:+.2f}, {x.hi:+.2f}]"
                tab.append(row)
        return pd.DataFrame(tab)
    paired=diffs(['BA','CA','DC','DB','DA'])
    summary=pd.DataFrame([dict(编号=a,实验=c['name'],时间=c['time'],时长下限秒=c['min'],时长上限秒=c['max'],容量=c['capacity']) for a,c in ARMS.items()])
    grid=small(m,dict(**labels,peak='峰值 MW',active_peak_pct='备用电源介入 %',feedback_active='平均绝对电价差 AUD/MWh',electricity='电费 AUD',sla_penalty='罚金 AUD'),list('ABCD'))
    return dict(grid=grid,design=summary,main=main,base=base,ci=paired,short=short,sensitive=sensitive,pressure=pressure,
          rotation=rotation,game=game,center=center,ci2=diffs(['EB','FB','GD','JD','HD','IB','HI','KB','LD']))

def publish():
    pretty=read_tables()
    plot(get('means'))
    tabs=dict(zip('用电 场景 竞争主表 履约主表 主配对区间 分窗口 筛选敏感性 容量诊断 业务错峰 价格博弈 逐中心 其他配对区间'.split(),pretty.values()))
    from evaluate import rival
    demo=[]
    for a in 'ABCD':
        path=ROOT/'runs'/a/'kestrel_288'/'101'
        j=pd.read_parquet(path/'jobs.parquet')
        r=j[j.job_id.astype(str)=='16461'].iloc[0]
        demo.append(dict(组别=a,订单=r.job_id,原签约=int(r.owner)+1,执行=int(r.executor)+1,到达=r.arrival-24,开始=r.start-24,交期=r.due-24,交付=r.delivered-24,等待小时=r.start-r.arrival,执行费=r.service,按时='是' if r.on_time else '否'))
    oldroot=rival.ROOT
    rival.ROOT=ROOT
    tab=pd.DataFrame([e for e in rival.evaluate(('B','kestrel',288,101)) if str(e['job_id'])=='16461'])
    rival.ROOT=oldroot
    tabs['案例调价']=tab
    tab.to_csv(OUT/'order16461_steps.csv',index=False)
    tabs['订单示例']=pretty['demo']=pd.DataFrame(demo)
    tabs['数据保留率']=pd.read_csv(ROOT/'data/retention.csv')
    for key,src in [('配对详情','paired'),('种子均值','means'),('种子标准差','sd'),('逐种子','seeds'),('中心原数','centers'),('同单对照','matched_mean'),('逐窗口同单','matched'),('多报价明细','competition'),('分时长','bands'),('原始配对差','diffs')]:
        tabs[key]=get(src)
    with pd.ExcelWriter(OUT/'results.xlsx',engine='xlsxwriter') as writer:
        hdr=writer.book.add_format({'bold':True,'bg_color':'#123D52','font_color':'white','valign':'vcenter'})
        fmt=writer.book.add_format({'num_format':'0.00##'})
        for tab,df in tabs.items():
            df.to_excel(writer,sheet_name=tab,index=False,na_rep='NA');ws=writer.sheets[tab]
            ws.set_row(0,30);ws.freeze_panes(1,2);ws.autofilter(0,0,len(df),len(df.columns)-1)
            for i,col in enumerate(df):
                ws.write(0,i,col,hdr)
                w=max(len(str(col).encode())+3,df[col].head(25).astype(str).apply(lambda x:len(x.encode())).max()+1 if df[col].dtype=='object' else 14)
                ws.set_column(i,i,min(45,max(w,14)),fmt if df[col].dtype.kind=='f' else None)
        page=writer.book.add_worksheet('图表')
        for pos,fn in [(1,'main'),(41,'arrivals'),(86,'retention')]:
            page.insert_image(pos,1,str(OUT/(fn+'.png')),{'x_scale':.50,'y_scale':.5})
    for label,df in pretty.items():df.to_csv(OUT/('zh_'+label+'.csv'),index=False,encoding='utf-8-sig')
    doc=(ROOT/'template.md').read_text()
    for name,df in pretty.items():doc=doc.replace('@@'+name+'@@',table(df))
    assert '@@' not in doc
    (ROOT/'REPORT.md').write_text(doc)
    html=markdown.markdown(doc,extensions=['tables','sane_lists','fenced_code'])
    for fn in ['main','arrivals','retention']:
        ref='results/'+fn+'.png'
        html=html.replace(ref,'data:image/png;base64,'+base64.b64encode((ROOT/ref).read_bytes()).decode('ascii'))
    html=html.replace('<table>','<div><table>').replace('</table>','</table></div>')
    (ROOT/'REPORT.html').write_text("""<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>修改任务轨迹后的竞争实验</title><style>body{margin:0;font:16px/1.75 system-ui,sans-serif;color:#19374b;background:#edf3f5}main{max-width:1100px;padding:3vw 4vw;margin:auto;background:white}h2{margin-top:2em;border-top:3px solid #187069;padding-top:.7em}strong{color:#08716a}img{width:100%}div,pre{overflow:auto}table{width:100%;font:14px/1.7 system-ui,sans-serif;border-collapse:collapse;font-variant-numeric:tabular-nums}th{background:#123d52;color:white}td,th{text-align:right;white-space:nowrap;border-bottom:1px solid #dee6ec;padding:.55em}td:first-child,th:first-child{text-align:left}tr:nth-child(even){background:#f0f5f8}code{background:#f2f6f8} @media print{body{font-size:10pt}table{font-size:7.5pt}th{color:black}tr{break-inside:avoid}}</style><main>"""+html+'</main></html>')
if __name__=='__main__':publish()

