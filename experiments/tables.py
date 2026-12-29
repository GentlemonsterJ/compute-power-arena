"""Publication tables, paired differences and conditional t intervals."""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import t
from experiments.gpu import CFG, location, CASES

LABEL={'alibaba':'Alibaba Spot A100','kestrel':'Kestrel H100','seren':'Acme Seren','kalos':'Acme Kalos','ali_mixed':'Alibaba multi-SKU'}
MAIN=['Tasks','Before Due','Slowdown','Benefits','Energy Wasted','Ratio']
FIX=['Market Share','Benefits','SLA Violation','GPU Utilization']
SUMMARY=MAIN+['Services','Service','Jain','Multi Bid','Zero Price','Mean Wait','Deadline Miss','On time submitted',
             'SLA Violation','Task Completion Rate','Market Share','Average Winning Price','GPU Utilization',
             'Window GPU Utilization','won','ontime','multiple','zero','retries','revenue','penalties','estimate_penalty','available','used','local_wh']
SCENARIOS=dict(zip(CFG['markets'][:5],['Cooperative','25% Aggressive','50% Aggressive','75% Aggressive','100% Aggressive']))
OPP=['000','100','110','111']

def statistics(frame,keys,cols):
    groups=frame.groupby(keys,sort=False)[cols]
    avg=groups.mean().stack(future_stack=True).rename('mean')
    std=groups.std().stack(future_stack=True).rename('std')
    n=groups.count().stack(future_stack=True).rename('n')
    out=pd.concat([avg,std,n],axis=1)
    out.index.names=list(keys)+['metric']
    margin=t.ppf(.975,out.n-1)*out['std']/np.sqrt(out.n)
    out['lo95']=out['mean']-margin
    out['hi95']=out['mean']+margin
    return out.reset_index()

def paired(df):
    index=['case','seed','scope']
    sub=df.set_index(index+['policy'])[SUMMARY]
    frames=[]
    for opp in OPP:
        left=sub.xs('0'+opp,level='policy')
        right=sub.xs('1'+opp,level='policy')
        assert left.index.is_unique and left.index.equals(right.index)
        frames.append((right-left).reset_index().assign(opponents=opp))
    return pd.concat(frames,ignore_index=True)

def cell(a,b,m):
    digits=5 if m=='Ratio' else (0 if m=='Benefits' else 2)
    return f'{a:.{digits}f} ± {b:.{digits}f}' if np.isfinite(a) else 'N/A'

def export(rows,headers,cols,stem,caption):
    tab=pd.DataFrame(rows,columns=headers+cols)
    tab.to_csv(stem.with_suffix('.csv'),index=False)
    stem.with_suffix('.md').write_text(tab.to_markdown(index=False,disable_numparse=True)+'\n')
    def fmt(x):
        return str(x).replace('%',r'\%').replace('±',r'$\pm$')
    latex=[r'\begin{table*}[t]',r'\centering',r'\caption{'+caption+r'. Mean $\pm$ sample SD over 12 paired seeds. Benefits in simulated units.}',
           r'\label{tab:'+str(stem.relative_to('tables')).replace('/','-').replace('_','-')+'}',
           r'\setlength{\tabcolsep}{4pt}\small',r'\resizebox{\textwidth}{!}{%',
           r'\begin{tabular}{'+'l'*len(headers)+'r'*len(cols)+'}',r'\toprule']
    for i,row in enumerate([list(tab.columns)]+tab.values.tolist()):
        latex.append(' & '.join(map(fmt,row))+r' \\')
        if not i: latex.append(r'\midrule')
    latex.extend([r'\bottomrule',r'\end{tabular}}',r'\end{table*}'])
    stem.with_suffix('.tex').write_text('\n'.join(latex)+'\n')

def make_tables(name,summary):
    indexed=summary.set_index(['case','scope','policy','metric'])
    def values(case,scope,pol,cols):
        data=indexed.loc[[(case,scope,pol,m) for m in cols]]
        return [cell(a,b,m) for a,b,m in zip(data['mean'],data['std'],cols)]
    for case in CASES:
        dest=Path('tables')/name
        if case!='medium': dest=dest/case
        dest.mkdir(exist_ok=True,parents=True)
        for scope in ['DC0','DC1','DC2','DC3','system']:
            rows=[[label]+values(case,scope,p,MAIN) for p,label in SCENARIOS.items()]
            export(rows,['Market Scenario'],MAIN,dest/('main' if scope=='DC0' else scope),
                   f'{LABEL[name]}, {scope}, {case}')
        rows=[]
        for opp in OPP:
            for bit,label in enumerate(['Non-aggressive','Aggressive']):
                rows.append([label,'DC1-3 = '+opp]+values(case,'DC0',str(bit)+opp,FIX))
        export(rows,['Strategy','Opponent Configuration'],FIX,dest/'fixed',
               f'{LABEL[name]}, DC0 under reverse Vickrey, {case}')

def main():
    summaries=[]; paired_rows=[]; daily=[]
    for name in LABEL:
        path=location(name)
        data=pd.read_csv(path/'metrics.csv',dtype={'policy':str})
        s=statistics(data,['case','scope','policy'],SUMMARY)
        s.insert(0,'trace',name)
        s.to_csv(path/'summary.csv',index=False,na_rep='N/A')
        summaries.append(s)
        delta=paired(data)
        delta.to_csv(path/'paired_seeds.csv',index=False,na_rep='N/A')
        d=statistics(delta,['case','scope','opponents'],SUMMARY)
        d.insert(0,'trace',name)
        d.to_csv(path/'paired.csv',index=False,na_rep='N/A')
        paired_rows.append(d)
        make_tables(name,s)
        day=pd.read_csv(path/'by_day.csv',dtype={'policy':str})
        base=day[day.policy=='0000'].set_index('day')
        alt=day[day.policy=='1000'].set_index('day')
        daily.append(pd.DataFrame({'trace':name,'submitted':base.orders,'dc0_delta':alt.dc0_benefits-base.dc0_benefits,
                                   'system_delta':alt.system_benefits-base.system_benefits,
                                   'dc0_share_delta_pp':100*(alt.dc0_wins/alt.awards-base.dc0_wins/base.awards),
                                   'late_delta_pp':100*(alt.late/alt.awards-base.late/base.awards)}).reset_index())
    pd.concat(daily).to_csv('tables/daily_deltas.csv',index=False)
    pd.concat(summaries).to_csv('tables/all_metrics.csv',index=False,na_rep='N/A')
    pd.concat(paired_rows).to_csv('tables/paired_differences.csv',index=False,na_rep='N/A')
if __name__=='__main__': main()
