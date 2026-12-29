"""Matched comparisons. Four rotations are averaged inside each seed."""
import json
import pandas as pd
import numpy as np
from scipy.stats import t
import xlsxwriter
from experiments.ewa import B,ROOT,TAB,C,SPEC,RUNS,ROLES,sha
from src.metrics.five import METRICS,HEADER,SYSTEM,require
from experiments.report_five import latex
SCENES={'R':'A  /  Three Regular opponents','G':'A  /  Three Aggressive opponents','ALL':'B  /  Four identical policies'}
METHODS=['Da Costa-Regular','Da Costa-Aggressive','EWA-Realized']+[f'EWA-Counterfactual (δ={x:.1f})' for x in C['deltas'] if x]
AUX=['won','revenue','penalties','late','unfinished','average_price','fine_per_win']
def joined(root):
    c,m=[pd.read_csv(root/(k+'.csv'),dtype={'method':str},float_precision='round_trip') for k in ['centers','system']]
    z=c.merge(m[['dataset','method','seed']+SYSTEM],on=['dataset','method','seed'],validate='many_to_one')
    z['average_price']=z.revenue/z.won.replace(0,np.nan)
    z['fine_per_win']=z.penalties/z.won.replace(0,np.nan)
    return z
def panel():
    old=joined(B);new=joined(ROOT);parts=[]
    for scene in SCENES:
        for dc in range(4):
            for j,tag in enumerate(METHODS):
                if j<2:
                    key=str(j)*4 if scene=='ALL' else ''.join(str(j) if i==dc else str(int(scene=='G')) for i in range(4))
                    sample=old
                else:
                    suffix='ALL' if scene=='ALL' else scene+str(dc)
                    key=f'd{round(C["deltas"][j-2]*10)}_{suffix}'
                    sample=new
                f=sample[(sample.method==key)&(sample.dc==dc)].copy()
                require(len(f)==len(SPEC['seeds'])*len(SPEC['datasets']),'missing run')
                f['condition']='extra' if j>=3 else 'primary'
                f['scene']=scene;f['Method']=tag
                parts.append(f)
    all_dc=pd.concat(parts,ignore_index=True)
    keys=['dataset','scene','condition','Method','seed']
    grouped=all_dc.groupby(keys,sort=False)
    require(grouped.size().eq(4).all(),'rotations')
    avg=grouped[METRICS+AUX].mean().reset_index()
    avg['dc']='avg'
    return all_dc,avg

def stats(df):
    rows=[]
    for key,g in df.groupby(['dataset','scene','dc','condition','Method'],sort=False):
        for col in METRICS+AUX:
            v=g[col].dropna()
            n=len(v)
            m=v.mean();s=v.std(ddof=1);band=s*t.ppf(.975,n-1)/np.sqrt(n) if n>1 else np.nan
            rows.append([*key,col,n,m,s,m-band,m+band])
    return pd.DataFrame(rows,columns=['dataset','scene','dc','condition','Method','metric','n','mean','std','ci_low','ci_high'])

def pair_delta(avg):
    rows=[]
    for (_,scene),g in avg.groupby(['dataset','scene']):
        ewa=g[g.Method==METHODS[2]].set_index('seed').copy()
        for base in METHODS[:2]:
            d=ewa.copy()
            d[METRICS]=ewa[METRICS]-g[g.Method==base].set_index('seed')[METRICS]
            d['Method']='EWA-Realized minus '+base
            rows.append(d.reset_index())
    changes=pd.concat(rows,ignore_index=True)
    changes[['dataset','seed','scene','Method']+METRICS].to_csv(TAB/'paired_seeds.csv',index=False,na_rep='NA')
    stats(changes).query('metric in @METRICS').to_csv(TAB/'paired.csv',index=False,na_rep='NA')

def cells(frame):
    out=[];numbers=[]
    for tag in METHODS:
        d=frame[frame.Method==tag].set_index('metric')
        values=[tag];means=[tag]
        for i,col in enumerate(METRICS):
            v=d.loc[col];q=0 if i==0 else 2
            values.append('NA' if not v.n else f'{v["mean"]:,.{q}f} ± {v["std"]:,.{q}f}')
            means.append(v['mean'])
        out.append(values);numbers.append(means)
    return pd.DataFrame(out,columns=HEADER),pd.DataFrame(numbers,columns=HEADER)

def tables(report):
    pages=[]
    for n,cfg in SPEC['datasets'].items():
        root=TAB/n
        root.mkdir(parents=True,exist_ok=True)
        first=[];full=[]
        for dc in ['avg',0,1,2,3]:
            focal='轮换均值' if dc=='avg' else 'DC'+str(dc)
            for sc,desc in SCENES.items():
                part=report[(report.dataset==n)&(report.scene==sc)&(report.dc==dc)]
                tab,mean=cells(part)
                label=('四中心均值' if sc=='ALL' and dc=='avg' else focal)
                pages.append((n,sc,dc,label,tab))
                stem=root/(sc+'_'+('avg' if dc=='avg' else 'DC'+str(dc)))
                tab.to_csv(stem.with_suffix('.csv'),index=False,encoding='utf-8-sig')
                mean.to_csv(root/(stem.name+'_means.csv'),index=False,na_rep='NA',encoding='utf-8-sig')
                notes='前三列指标为单中心表现，后两列为全市场表现。先按种子汇总，再对 12 个种子计算均值和样本标准差。'
                title=cfg['name']+' · '+desc+' · '+label
                md='## '+title+'\n\n'+notes+'\n\n'+tab.iloc[:3].to_markdown(index=False,disable_numparse=True)+'\n\n**额外信息条件，单独报告**\n\n'+tab.iloc[3:].to_markdown(index=False,disable_numparse=True)+'\n\n'
                stem.with_suffix('.md').write_text(md)
                title_en=cfg['name']+' / '+desc+(' / per-center mean' if dc=='avg' else f' / DC{dc}')
                body=latex(tab.iloc[:3],title_en)+latex(tab.iloc[3:],title_en+' / additional bid information')
                stem.with_suffix('.tex').write_text(body.replace('δ',r'$\delta$'))
                full.append(md)
                if dc=='avg':first.append(md)
        (root/'summary.md').write_text(''.join(first))
        (root/'all.md').write_text(''.join(full))
    return pages

def workbook(pages,detail,avg,report,diag):
    book=xlsxwriter.Workbook(TAB/'ewa.xlsx')
    def fmt(bg,fg='white',size=11,bold=True,align='left'):
        return book.add_format(dict(bg_color=bg,font_color=fg,font_name='Calibri',font_size=size,bold=bold,align=align,valign='vcenter',indent=1))
    navy='#102C45';teal='#00685F';orange='#924614'
    title=fmt(navy,size=15)
    primary=fmt('#255575')
    ext=fmt(orange)
    market=fmt(teal)
    note=fmt('#E9F1F7',navy,11,False)
    styles={(area,j,red):fmt(['#F3F7FA','#FFF4E9'][area] if j<4 else ['#E6F5F2','#FFF4E9'][area],
                                '#A63127' if red else navy if j<4 else teal,11,j==0,'right' if j else 'left')
              for area in (0,1) for j in range(6) for red in [0,1]}
    for dc in ['avg',0,1,2,3]:
        for n,cfg in SPEC['datasets'].items():
            name='H100' if n=='kestrel' else 'A100'
            sh=book.add_worksheet(name+(' 汇总' if dc=='avg' else f' DC{dc}'))
            sh.freeze_panes(2,1);sh.hide_gridlines(2);sh.set_zoom(78)
            sh.set_tab_color(teal if dc=='avg' else '#527596')
            sh.set_landscape();sh.fit_to_pages(1,1)
            for j,width in enumerate([37,26,23,30,28,36]):sh.set_column(j,j,width)
            sh.set_row(0,32)
            sh.merge_range(0,0,0,5,cfg['name']+f'    /    EWA Seller (Adapted)      ·      {cfg["orders"]:,} 单      ·      4 × {cfg["gpu_per_center"]} 张卡      ·      {cfg["window_hours"]:,} 小时',title)
            sh.set_row(1,25)
            sh.merge_range(1,0,1,5,'均值 ± 样本标准差，12 个配对种子。前三项为单中心，后两项为市场。橙色区使用额外的竞价信息，单独列示。',note)
            for i,(_,sc,_,label,table) in enumerate(p for p in pages if p[0]==n and p[2]==dc):
                start=3+10*i
                sh.merge_range(start,0,start,5,SCENES[sc]+'     ·     '+label,primary)
                sh.set_row(start,22)
                for j,col in enumerate(HEADER):sh.write(start+1,j,col,market if j>=4 else primary)
                sh.merge_range(start+5,0,start+5,5,'扩展实验    /    当前轮其他中心报价可见，仅用于计算假想收益',ext)
                for k,values in enumerate(table.values.tolist()):
                    row=start+2+k+(k>=3)
                    sh.set_row(row,21)
                    for j,val in enumerate(values):sh.write_string(row,j,val,styles[int(k>=3),j,int(val.startswith('-'))])
            sh.merge_range(33,0,33,5,'DC0 至 DC3 对应第 1 至第 4 家中心。A 每个种子内先做四次替换平均。B 每个种子内先取四中心均值，市场指标只计一次。',note)
    num=book.add_format({'num_format':'#,##0.0000;[Red]-#,##0.0000;0'})
    for label,data in [('均值和置信区间',report),('配对差值',pd.read_csv(TAB/'paired.csv')),('逐种子',avg),
                       ('轮换原始值',detail),('学习诊断',diag),('验证集',pd.read_csv(ROOT/'validation.csv'))]:
        sh=book.add_worksheet(label);sh.freeze_panes(1,3);sh.set_zoom(80);sh.set_row(0,26)
        sh.autofilter(0,0,len(data),len(data.columns)-1)
        for j,col in enumerate(data):
            sh.set_column(j,j,max(15,6+len(col),43 if col=='Method' else 34 if col=='metric' else 19))
            sh.write(0,j,col,primary)
            for i,x in enumerate(data[col],1):
                if pd.isna(x): sh.write_string(i,j,'NA')
                elif isinstance(x,str):sh.write_string(i,j,x)
                else:sh.write(i,j,x,num if data[col].dtype.kind=='f' else None)
    book.close()

def main():
    check=json.loads((ROOT/'audit.json').read_text())
    require(check['status']=='PASS','verify before reporting')
    TAB.mkdir(parents=True,exist_ok=True)
    detail,avg=panel()
    detail.to_csv(TAB/'rotations.csv',index=False,na_rep='NA')
    avg.to_csv(TAB/'per_seed.csv',index=False,na_rep='NA')
    report=stats(pd.concat([detail,avg],ignore_index=True))
    report.to_csv(TAB/'statistics.csv',index=False,na_rep='NA')
    report[(report.dc=='avg')].pivot(index=['dataset','scene','condition','Method'],columns='metric',values='mean').reset_index().to_csv(TAB/'means.csv',index=False,na_rep='NA')
    pair_delta(avg)
    pages=tables(report)
    diag=pd.read_csv(ROOT/'diagnostics.csv')
    diag['scene']=np.where(diag.role=='ALL','ALL',diag.role.str[0])
    diag.groupby(['dataset','scene','delta']).mean(numeric_only=True).drop(columns=['dc','seed']).to_csv(TAB/'learning_summary.csv')
    workbook(pages,detail,avg,report,diag)
    print('center tables',len(pages),'matched seed rows',len(avg),'xlsx ready')
if __name__=='__main__':main()
