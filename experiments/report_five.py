"""Render verified results. Center metrics and market metrics stay separate on disk."""
import json
import numpy as np
import pandas as pd
from scipy.stats import t
import xlsxwriter
from experiments.five import ROOT,TABLES,SPEC
from src.metrics.five import METRICS,CENTER,SYSTEM,HEADER

NAVY='#142C44'
TEAL='#00685F'
SKY='#EAF1F8'
MINT='#E3F3EF'
RED='#A43727'
GRAY='#496279'
SEEDS=SPEC['seeds']
LABELS=SPEC['methods']
N=len(SEEDS)
INFO=f'Mean ± sample SD  /  {N} paired seeds'
KEY=['dataset','method','seed']

def load(file):
    return pd.read_csv(ROOT/(file+'.csv'),dtype={'method':str},float_precision='round_trip',keep_default_na=False,na_values=['NA'])

def statistics(centers,market):
    rows=[]
    for frame,columns,keys in [(centers,CENTER,['dataset','method','dc']),(market,SYSTEM,['dataset','method'])]:
        for key,group in frame.groupby(keys,sort=False):
            dataset,method=key[:2]
            scope=f'DC{key[2]}' if len(key)>2 else 'market'
            for col in columns:
                x=group[col].dropna()
                count=len(x)
                std=x.std(ddof=1)
                mean=x.mean()
                width=t.ppf(.975,count-1)*std/np.sqrt(count) if count>1 else np.nan
                rows.append(dict(dataset=dataset,method=method,scope=scope,metric=col,n=count,
                                 mean=mean,std=std,ci95_low=mean-width,ci95_high=mean+width))
    return pd.DataFrame(rows)

def show(value,digits):
    return 'NA' if pd.isna(value) else f'{value:,.{digits}f}'

def display(stats,name,dc):
    rows=[]
    avg=[]
    group=stats[(stats.dataset==name)&stats.scope.isin([f'DC{dc}','market'])].set_index(['method','metric'])
    for method,label in LABELS.items():
        cells=[label]
        numbers=[label]
        for index,col in enumerate(METRICS):
            item=group.loc[(method,col)]
            digits=0 if index==0 else 2
            numbers.append(item['mean'])
            cells.append('NA' if not item.n else show(item['mean'],digits)+' ± '+show(item['std'],digits))
        rows.append(cells)
        avg.append(numbers)
    return pd.DataFrame(rows,columns=HEADER),pd.DataFrame(avg,columns=HEADER)

def latex(frame,title):
    def escape(string):
        return (string.replace('&',r'\&').replace('%',r'\%').replace('_',r'\_')
                .replace('↑',r'$\uparrow$').replace('↓',r'$\downarrow$').replace('±',r'$\pm$'))
    lines=[r'\begin{table*}[t]',r'\centering',
           r'\caption{'+escape(title)+r'. Center metrics in columns 2--4 and market metrics in columns 5--6. Mean $\pm$ sample SD over '+str(N)+r' paired seeds. All bids use reverse Vickrey settlement.}',
           r'\setlength{\tabcolsep}{4pt}',r'\resizebox{\textwidth}{!}{%',r'\begin{tabular}{lrrrrr}',r'\toprule']
    for i,row in enumerate([list(frame.columns)]+frame.values.tolist()):
        lines.append(' & '.join(map(escape,row))+r' \\')
        if i==0: lines.append(r'\midrule')
    return '\n'.join(lines+[r'\bottomrule',r'\end{tabular}}',r'\end{table*}',''])

def export(name,cfg,dc,frame,avg):
    root=TABLES/name
    root.mkdir(exist_ok=True,parents=True)
    stem=root/f'DC{dc}'
    title=f'{cfg["name"]} / DC{dc}'
    frame.to_csv(stem.with_suffix('.csv'),index=False,na_rep='NA',encoding='utf-8-sig')
    avg.to_csv(root/f'DC{dc}_means.csv',index=False,na_rep='NA',encoding='utf-8-sig')
    stem.with_suffix('.tex').write_text(latex(frame,title))
    return ('## '+title+f'\n\n{cfg["orders"]:,} 条有效订单，4 × {cfg["gpu_per_center"]} 张卡，固定 {cfg["window_hours"]:,} 小时。'
            +f'前三项为 DC{dc}，后两项为整个市场。{N} 个配对种子的均值 ± 样本标准差。\n\n'
            +frame.to_markdown(index=False,disable_numparse=True)+'\n\n'
            +'四位编码依次为 DC0 至 DC3，1 为激进。RV 表示逆向二价。合作报价沿用收益排序，在此也用二价结算，与 1111 逐单相同。收益为仿真单位。\n')

def pdf_page(pdf,cfg,dc,frame,page,total):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    f=plt.figure(figsize=(13.4,9.4))
    def box(x,y,w,h,color):
        f.add_artist(Rectangle((x,y),w,h,facecolor=color,edgecolor='none',zorder=-1))
    def text(x,y,msg,size=10,color=NAVY,bold=False,align='left'):
        f.text(x,y,msg,fontsize=size,fontweight='bold' if bold else 'normal',color=color,ha=align,va='center')
    text(.04,.957,'GPU MARKET     /     FIXED-WINDOW REPLAY',10,TEAL,True)
    text(.96,.957,f'{page:02d}    /    {total:02d}',10,GRAY,False,'right')
    text(.04,.905,cfg['name']+f'    /    DC{dc}',20,NAVY,True)
    text(.96,.90,INFO,11,GRAY,False,'right')
    text(.04,.86,f'{cfg["orders"]:,} arrivals      •      4 × {cfg["gpu_per_center"]} GPUs      •      {cfg["window_hours"]:,} h      •      Reverse Vickrey settlement',11,GRAY)
    edges=[.04,.248,.418,.541,.685,.817,.96]
    box(.04,.795,.208,.038,NAVY)
    box(.248,.795,.437,.038,'#234669')
    box(.685,.795,.275,.038,TEAL)
    for x,txt in [(.052,'BIDDING'),(.26,f'DC{dc}     /     CENTER'),(.697,'ALL FOUR CENTERS     /     MARKET')]:
        text(x,.814,txt,9,'white',True)
    box(.04,.732,.645,.063,SKY)
    box(.685,.732,.275,.063,MINT)
    for j,col in enumerate(HEADER):
        title=col.replace('Violation Rate','Violation\nRate').replace('Utilization','\nUtilization').replace('Completion Rate','\nCompletion Rate')
        text(edges[j+1]-.012 if j else .052,.764,title,10,NAVY,True,'right' if j else 'left')
    dy=.58/len(frame)
    for i,row in enumerate(frame.values.tolist()):
        y=.732-(i+1)*dy
        box(.04,y,.645,dy,'#F2F6FA' if i%2 else '#FCFDFE')
        box(.685,y,.275,dy,'#EDF7F5' if i%2 else '#F7FBFA')
        for j,value in enumerate(row):
            color=TEAL if j>3 else RED if j==1 and value.startswith('-') else NAVY
            text(edges[j+1]-.012 if j else .052,y+dy/2,value,min(10.25,dy*310),color,j==0,'right' if j else 'left')
    box(.04,.151,.92,.0015,'#C7D7E2')
    text(.04,.12,'Bits identify DC0 through DC3 in order.  1 = aggressive, 0 = non-aggressive.  RV = reverse Vickrey.  Benefits use simulated currency units.',10,GRAY)
    text(.04,.088,'Cooperative bids retain gain ranking under common settlement. They reproduce 1111 exactly and are not a separate statistical sample.',10,GRAY)
    text(.04,.056,'Market share and on-time completion use all arrivals. SLA violations include unfinished awards. GPU utilization uses all installed card-hours.',10,GRAY)
    pdf.savefig(f)
    plt.close(f)

def workbook(pages,detail,stats,market):
    book=xlsxwriter.Workbook(TABLES/'five_metrics.xlsx')
    def fmt(bg,fg='white',size=11,bold=True,align='left'):
        return book.add_format(dict(bg_color=bg,font_color=fg,font_name='Calibri',font_size=size,bold=bold,
                                   align=align,valign='vcenter',indent=1))
    top=fmt(NAVY,size=15)
    head=fmt('#234669')
    syshead=fmt(TEAL)
    note=fmt(SKY,GRAY,11,False)
    cells={(col,par):fmt((['#F8FCFB',MINT] if col>=4 else ['#FFFFFF',SKY])[par],
                         RED if col<0 else TEAL if col>=4 else NAVY,11,col==0,'right' if col else 'left')
           for col in range(-1,6) for par in [0,1]}
    for name,cfg,dc,frame in pages:
        sheet=book.add_worksheet(('H100' if name=='kestrel' else 'A100')+f' DC{dc}')
        sheet.hide_gridlines(2)
        sheet.set_tab_color(TEAL if name=='alibaba' else '#234669')
        sheet.set_landscape()
        sheet.fit_to_pages(1,1)
        sheet.set_zoom(85)
        sheet.freeze_panes(4,1)
        for j,width in enumerate([30,29,23,30,26,36]):
            sheet.set_column(j,j,width)
        sheet.set_row(0,35)
        sheet.merge_range(0,0,0,5,cfg['name']+f'    /    DC{dc}     ·     {N} 个配对种子，均值 ± 样本标准差',top)
        sheet.set_row(1,26)
        sheet.merge_range(1,0,1,5,f'{cfg["orders"]:,} 条有效到达订单     |     4 × {cfg["gpu_per_center"]} 张 GPU     |     固定 {cfg["window_hours"]:,} 小时     |     统一逆向二价拍卖',note)
        sheet.write(2,0,'报价配置',head)
        sheet.merge_range(2,1,2,3,f'DC{dc}   /   单中心',head)
        sheet.merge_range(2,4,2,5,'四个中心合计   /   全市场',syshead)
        sheet.set_row(2,23)
        sheet.set_row(3,26)
        for j,c in enumerate(HEADER):
            sheet.write(3,j,c,syshead if j>=4 else head)
        for i,row in enumerate(frame.values.tolist()):
            sheet.set_row(i+4,22)
            for j,c in enumerate(row):
                sheet.write_string(i+4,j,c,cells[-1 if j==1 and c.startswith('-') else j,i%2])
        for i,txt in enumerate(['从左至右对应 DC0、DC1、DC2、DC3。1 为激进，0 为非激进。收益使用仿真货币单位。',
                '合作报价保留收益排序，按相同的逆向二价规则结算，结果与 1111 逐单一致。两行不可当作独立样本。',
                '份额和按时完成率的分母均为全部有效到达。已接未完成计违约。GPU 利用率按四个中心的物理卡时计算。',
                '统计明细含均值、样本标准差和 95% 置信区间。单中心明细含结算收入和实扣罚金。分母为零记 NA。']):
            p=len(frame)+5+i
            sheet.set_row(p,22)
            sheet.merge_range(p,0,p,5,txt,note)
    num=book.add_format({'num_format':'#,##0.0000;[Red]-#,##0.0000;0'})
    for label,df in [('统计明细',stats),('单中心明细',detail),('全市场明细',market)]:
        sheet=book.add_worksheet(label)
        sheet.freeze_panes(1,3)
        sheet.set_zoom(85)
        sheet.hide_gridlines(2)
        sheet.set_row(0,28)
        sheet.autofilter(0,0,len(df),len(df.columns)-1)
        for j,col in enumerate(df):
            sheet.set_column(j,j,max(14,len(col)+6,32 if col=='metric' else 0,20 if df[col].dtype.kind=='f' else 0))
            sheet.write(0,j,col,syshead if label=='全市场明细' else head)
            for i,v in enumerate(df[col],1):
                if pd.isna(v): sheet.write_string(i,j,'NA')
                elif isinstance(v,str): sheet.write_string(i,j,v)
                else: sheet.write(i,j,v,num if df[col].dtype.kind=='f' else None)
    book.close()

def main():
    from matplotlib.backends.backend_pdf import PdfPages
    audit=json.loads((ROOT/'audit.json').read_text())
    if audit['status']!='PASS' or json.loads((ROOT/'protocol.json').read_text())['protocol']!=SPEC:
        raise ValueError('First rerun simulation and audit')
    TABLES.mkdir(exist_ok=True,parents=True)
    c,s=load('centers'),load('system')
    stats=statistics(c,s)
    stats.to_csv(TABLES/'statistics.csv',index=False,na_rep='NA')
    c.merge(s[KEY+SYSTEM],on=KEY,validate='many_to_one')[KEY+['dc']+METRICS].to_csv(TABLES/'per_seed.csv',index=False,na_rep='NA')
    pages=[]
    for dc in range(4):
        for name,cfg in SPEC['datasets'].items():
            frame,avg=display(stats,name,dc)
            md=export(name,cfg,dc,frame,avg)
            (TABLES/name/f'DC{dc}.md').write_text(md)
            pages.append((name,cfg,dc,frame))
    for name,cfg in SPEC['datasets'].items():
        (TABLES/name/'all.md').write_text('\n'.join((TABLES/name/f'DC{dc}.md').read_text() for dc in range(4)))
    with PdfPages(TABLES/'five_metrics.pdf',metadata={'Title':'GPU market | Five metrics'}) as pdf:
        for page,(_,cfg,dc,frame) in enumerate(pages,1):
            pdf_page(pdf,cfg,dc,frame,page,len(pages))
    workbook(pages,c,stats,s)
    print(len(pages),'tables and',len(stats),'market/center statistics written to',TABLES)
if __name__=='__main__':
    main()
