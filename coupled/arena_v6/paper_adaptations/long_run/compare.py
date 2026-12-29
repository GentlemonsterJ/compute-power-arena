"""Paired long-run minus ten-episode test results and historical learning plots.

Run from coupled with the benchmark_v2 environment, after the trajectory audit:
python -m arena_v6.paper_adaptations.long_run.compare --root /absolute/path/to/new/results
"""
import argparse
import json
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

from ..report import HERE, LABELS, PATH, SEEDS, T95, ZH, check, require, strict_mean, verify


ARMS = ('mahrl', 'dron', 'nfsp')
DATASETS = ('Kestrel', 'Alibaba')
COLORS = ['#2874B6', '#D65B13', '#138577']
METRICS = ('profit delivery_cost coverage gpu_util peak planned_overload public_multi_rate '
           'public_signed_rate public_margin electricity fines profit_per_100h margin_per_100').split()
NAME = {**ZH, 'profit_per_100h': '总利润 AUD/100 到达卡时', 'margin_per_100': '公共直接收益 AUD/100 邀请',
        'reference':'参照版本','candidate':'比较版本','delta':'比较减参照', 'old':'参照均值', 'new':'比较均值',
        'old_sd':'参照标准差', 'new_sd':'比较标准差',
        'dataset':'数据', 'episodes':'训练回合数', 'best_episode':'所选回合', 'validations':'验证次数',
        'chosen_public':'所选验证公共收益/中心', 'chosen_profit':'所选验证利润/中心',
        'last_public':'末次验证公共收益/中心', 'last_profit':'末次验证利润/中心',
        'phase':'阶段', 'episode':'回合', 'n':'有效种子数', 'selected':'所选回合标记',
        'public_sd':'公共贡献标准差', 'profit_sd':'利润标准差', 'margin_gap':'所选减末次公共贡献',
        'profit_gap':'所选减末次经营利润', 'chosen_mean':'所选回合均值','last_mean':'末次回合均值',
        'gap':'所选减末次均值', 'gap_sd':'差值标准差'}


def read_test(root, plan, arm):
    m,c = verify(pd.read_csv(root/arm/'market.csv'), pd.read_csv(root/arm/'centers.csv'), arm, plan)
    m['profit_per_100h'] = 100*m.profit_total/m.reference_h.replace(0,np.nan)
    m['margin_per_100'] = 100*m.public_margin/m.public_n.replace(0,np.nan)
    return m,c


def paired_tests(root, reference):
    plan = pd.read_csv(HERE/'evaluation_plan.csv').set_index(PATH).sort_index()
    require(plan.index.is_unique and len(plan)==75, 'Invalid test plan')
    rows = []
    for arm in ARMS:
        old,oc = read_test(reference,plan,arm)
        new,nc = read_test(root,plan,arm)
        for keys,x,y in [('jobs public_n budget public_budget reference_h public_h local_rev',old,new),
                         ('gpus cpus local_n local_rev',oc,nc)]:
            check(x[keys.split()],y[keys.split()],f'Mismatched inputs for {arm}')
        key = ['window','arm','seed']
        def pool(frame,tag):
            by_week = strict_mean(frame.reset_index(),key,METRICS)
            both = by_week.assign(window=by_week.window.str.split().str[0])
            require(both.groupby(key).size().eq(2).all(), 'Missing week')
            return pd.concat([strict_mean(both,key,METRICS),by_week]).melt(
                id_vars=key,value_vars=METRICS,var_name='metric',value_name=tag)
        rows.append(pool(old,'old').merge(pool(new,'new'),on=key+['metric'],validate='one_to_one'))
    pairs=pd.concat(rows,ignore_index=True)
    pairs['delta']=pairs.new-pairs.old
    groups=pairs.groupby(['window','arm','metric'],sort=False)
    require(groups.seed.nunique().eq(5).all() and set(pairs.seed)==SEEDS, 'Missing seed')
    avg=groups.agg(old=('old','mean'),old_sd=('old','std'),new=('new','mean'),new_sd=('new','std'),
                   delta=('delta','mean'),sd=('delta','std'),n=('delta','count')).reset_index()
    avg.loc[avg.n!=5,['old','old_sd','new','new_sd','delta','sd']]=np.nan
    half=T95*avg.sd/np.sqrt(5)
    return avg.assign(lo=avg.delta-half,hi=avg.delta+half),pairs


def learning(root):
    records, chosen = [],[]
    for arm in ARMS:
        for ds in DATASETS:
            for seed in sorted(SEEDS):
                fit=root/arm/'fit'/ds.lower()/str(seed)
                meta=json.loads((fit/'trained.json').read_text())
                last,best = int(meta['episodes']),int(meta['best_episode'])
                df=pd.read_csv(fit/'learning.csv')
                require((meta['arm'],meta['dataset'],meta['seed']) == (arm,ds.lower(),seed),str(fit))
                require(df.verified.eq(True).all() and set(df.dataset)=={ds.lower()} and set(df.arm)=={arm}
                        and set(df.seed)=={seed} and set(df.dc)=={1,2,3,4}, f'Incorrect identity or audit {fit}')
                check(df.public_margin,df.public_rev-df.public_fine-df.public_electricity,'public reward')
                require(not df.duplicated(['window','episode','dc']).any(),f'Duplicate episode {fit}')
                g=df.groupby(['window','episode'])
                require(g.size().eq(4).all() and g.sample_seed.nunique().eq(1).all(),f'Incomplete episode {fit}')
                view=g[['public_margin','profit']].mean()
                require(set(view.loc['train'].index)==set(range(1,last+1)),f'Missing train records {fit}')
                val=view.loc['validation'].sort_index()
                require(best in val.index and val.index.max()==last and np.isfinite(view).all().all(),
                        f'Unvalidated selected episode or invalid score {fit}')
                check(val.loc[best,'public_margin'], val.public_margin.max(), f'Non-best validation {fit}')
                chosen.append(dict(dataset=ds,arm=arm,seed=seed,episodes=last,best_episode=best,
                                   validations=len(val),chosen_public=val.loc[best,'public_margin'],
                                   chosen_profit=val.loc[best,'profit'],last_public=val.iloc[-1].public_margin,
                                   last_profit=val.iloc[-1].profit))
                row=view.reset_index().rename(columns={'window':'phase'})
                records.append(row.assign(dataset=ds,arm=arm,seed=seed,selected=(
                    row.phase.eq('validation') & row.episode.eq(best))))
    frame=pd.concat(records,ignore_index=True)
    curve=frame.groupby(['dataset','arm','phase','episode'],sort=True).agg(
        n=('seed','count'),public_margin=('public_margin','mean'),profit=('profit','mean'),
        public_sd=('public_margin','std'),profit_sd=('profit','std')).reset_index()
    curve.loc[curve.n.ne(5),['public_margin','profit','public_sd','profit_sd']]=np.nan
    selected=pd.DataFrame(chosen)
    selected['margin_gap']=selected.chosen_public-selected.last_public
    selected['profit_gap']=selected.chosen_profit-selected.last_profit
    return frame,curve,selected


def validation_summary(checkpoints):
    by=checkpoints.groupby(['dataset','arm'],sort=False)
    rows=[]
    for metric,col in [('public_margin','public'),('profit','profit')]:
        gap='margin_gap' if col=='public' else 'profit_gap'
        s=by.agg(chosen_mean=('chosen_'+col,'mean'),last_mean=('last_'+col,'mean'),
                 gap=(gap,'mean'),gap_sd=(gap,'std'),n=(gap,'count')).reset_index()
        half=T95*s.gap_sd/np.sqrt(s.n)
        rows.append(s.assign(metric=metric,lo=s.gap-half,hi=s.gap+half))
    return pd.concat(rows,ignore_index=True)


def learning_plots(folder,frame,curve):
    for ds in DATASETS:
        fig,axes=plt.subplots(3,2,figsize=(10.5,8.0),layout='constrained')
        for i,(arm,color) in enumerate(zip(ARMS,COLORS)):
            for j,phase in enumerate(('train','validation')):
                ax=axes[i,j]
                def subset(f):
                    return f.loc[(f.dataset==ds)&(f.arm==arm)&(f.phase==phase)]
                for _,d in subset(frame).groupby('seed'):
                    ax.plot(d.episode,d.public_margin,color=color,alpha=.26,lw=.85)
                d=subset(curve)
                ax.plot(d.episode,d.public_margin,color=color,lw=1.6,
                        marker='o' if j else None,ms=3.6,mfc='white')
                if j:
                    s=subset(frame).query('selected')
                    ax.scatter(s.episode,s.public_margin,marker='D',s=22,facecolor='white',
                               edgecolor='#243340',linewidth=.95,zorder=5)
                if i==0:ax.set_title(('Training','Held-out validation')[j],fontweight='bold')
                if i==2:ax.set_xlabel('Episode')
                if j==0:ax.set_ylabel(LABELS[arm].split(' (')[0]+'\nAUD per DC')
                ax.grid(axis='y',color='#e0e4e7')
                ax.set_axisbelow(True)
                ax.xaxis.get_major_locator().set_params(integer=True)
        fig.suptitle(ds+'   /   Public-order margin by episode',fontsize=17,fontweight='bold')
        fig.legend(handles=[Line2D([],[],color='#456788',alpha=.45,lw=1,label='Single seed'),
                            Line2D([],[],color='#456788',lw=2,label='Mean where all five seeds are present'),
                            Line2D([],[],color='#243340',mfc='white',ls='',marker='D',ms=5,label='Selected checkpoint')],
                   loc='outside lower center',ncol=3,fontsize=11,frameon=False)
        fig.savefig(folder/f'{ds}_learning.png',dpi=200)
        plt.close(fig)


def test_plot(folder,summary,reference,candidate):
    fig,axes=plt.subplots(1,2,figsize=(10,3.9),layout='constrained',sharey=True)
    for ax,(key,label) in zip(axes,[('profit','AUD per DC per week'),
                                    ('profit_per_100h','AUD per 100 reference GPU-hours')]):
        names=[]
        for j,ds in enumerate(DATASETS):
            for i,arm in enumerate(ARMS):
                r=summary.loc[(summary.window==ds)&(summary.arm==arm)&(summary.metric==key)].iloc[0]
                y=-(4*j+i)
                names.append((y,ds+'   '+LABELS[arm].split(' (')[0]))
                ax.errorbar(r.delta,y,xerr=max(0,r.hi-r.delta),marker='os'[j],ls='none',mfc='white',
                            ms=6,lw=1.6,capsize=4,color=COLORS[i])
        ax.axvline(0,color='#343e46',lw=1,ls='--')
        ax.set_yticks(*zip(*names))
        ax.grid(axis='x',color='#e0e4e7')
        ax.set_axisbelow(True)
        ax.set_xlabel(label)
        ax.margins(y=.13)
    desc={'old10':'original episode 10','expanded10':'expanded episode 10',
          'selected':'selected model','last':'final episode'}
    fig.suptitle(f"{desc[candidate].capitalize()} minus {desc[reference]}  /  paired 95% intervals",fontweight='bold')
    name='paired_profit' if (reference,candidate)==('old10','selected') else f'profit_{candidate}_vs_{reference}'
    fig.savefig(folder/f'{name}.png',dpi=220)
    plt.close(fig)


def workbook(folder,tables):
    guide=[
        ('对照','原实验固定用第 10 回合。本轮扩大历史训练集，延长训练并按验证集选模。验证和测试划分相同，差值反映整套训练方案。'),
        ('训练集','历史训练起点从 Kestrel 的 72 h 提前到 60 h，从 Alibaba 的 216 h 提前到 168 h。依据此前可见数据校准，训练期 Kestrel 从 130 卡改为 124 卡，Alibaba 保持 4 卡。'),
        ('版本','old10 代表上一轮第 10 回合。expanded10 代表扩大历史集后第 10 回合。selected 代表本轮验证集选出的检查点。last 代表末回合。'),
        ('训练因素','expanded10 减 old10 可观察样本和训练容量变化。last 减 expanded10 对照固定末回合的延长训练。selected 减 last 反映验证选模变化。'),
        ('配对','同数据、同方法、同种子和同测试周对齐。先平均每周的 GPU 布局，再对两周等权。测试变化均为比较版本减参照版本。'),
        ('区间','按 101 至 105 五个种子配对，用自由度 4 的双侧 t 区间。区间未校正多重比较，无法代表不同真实时间段的波动。'),
        ('利润','经营利润按每中心每周 AUD。每百卡时利润按四中心经营利润合计除以全部到达参考 GPU·h 再乘 100，含拒单。'),
        ('公共收益','测试公共贡献为四中心公共收入减对应罚金及增量电费。每百次邀请指标以全部公共订单数为分母，含流标。'),
        ('比率','各项比率在每条轨迹内计算后再做平均。变化的单位是百分点。分母为零记为 NA，未满五个配对种子的该项均值及区间留空。'),
        ('历史曲线','训练和验证按各自历史片段统计单家公共贡献，单位 AUD。训练含探索，验证不含探索。各片段需求压力和长度不同，不把两列数值直接相减。'),
        ('选模','每个种子独立选择四家平均公共贡献最高的验证回合。仅在五个种子都有记录时绘制均值，提前停止后的缺失轮次不填补。'),
        ('验证差值','验证表按每中心 AUD 计算所选减末次，供诊断训练变化。按同一验证集选优会抬高所选分数。评估泛化请看测试配对汇总。')]
    dest=folder/'training_comparison.xlsx'
    sheets={'说明':pd.DataFrame(guide,columns=['项目','说明']),**tables}
    with pd.ExcelWriter(dest,engine='openpyxl') as writer:
        for title,source in sheets.items():
            df=source.copy()
            if 'arm' in df:df['arm']=df.arm.map(LABELS)
            if 'metric' in df:df['metric']=df.metric.replace(NAME)
            df.rename(columns=NAME).to_excel(writer,index=False,na_rep='NA',sheet_name=title)
            ws=writer.sheets[title]
            ws.freeze_panes='B2' if title=='说明' else ('F2' if 'candidate' in source else 'D2')
            ws.auto_filter.ref=ws.dimensions
            ws.sheet_view.showGridLines=False
            ws.row_dimensions[1].height=23
            for j,cell in enumerate(ws[1],1):
                cell.font=Font(bold=True,color='FFFFFF')
                cell.fill=PatternFill('solid',fgColor='164B70')
                ws.column_dimensions[get_column_letter(j)].width=(
                    155 if cell.value=='说明' else 30 if cell.value in ['方法','指标'] else max(16,2*len(cell.value)+2))
            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    if isinstance(cell.value,float):
                        cell.number_format='#,##0.0000;[Red]-#,##0.0000;0.0000'
    wb=load_workbook(dest,read_only=True)
    try:
        for name,df in sheets.items():
            require(wb[name].max_row==len(df)+1 and wb[name].max_column==len(df.columns),name)
    finally:wb.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    root=parser.parse_args().root.resolve()
    require(root.is_dir() and root!=(HERE/'results').resolve(),'Supply a separate long-run results directory')
    runs={'old10':HERE/'results','selected':root}
    comparisons=[('old10','selected')]
    if any((root/'epoch010'/arm/'market.csv').is_file() for arm in ARMS):
        runs['expanded10']=root/'epoch010'
        comparisons.extend([('old10','expanded10'),('expanded10','selected')])
    if any((root/'last'/arm/'market.csv').is_file() for arm in ARMS):
        runs['last']=root/'last'
        comparisons.append(('last','selected'))
        if 'expanded10' in runs:
            comparisons.append(('expanded10','last'))
    all_stats,all_seeds=[],[]
    for ref,candidate in comparisons:
        stats,seed_rows=paired_tests(runs[candidate],runs[ref])
        for df in (stats,seed_rows):
            df.insert(0,'candidate',candidate)
            df.insert(0,'reference',ref)
        all_stats.append(stats)
        all_seeds.append(seed_rows)
    summary,pairs=pd.concat(all_stats,ignore_index=True),pd.concat(all_seeds,ignore_index=True)
    frame,curve,chosen=learning(root)
    val=validation_summary(chosen)
    out=root/'comparison'
    plt.rcParams.update({'font.family':'STIXGeneral','font.size':12,'axes.spines.top':False,'axes.spines.right':False})
    with tempfile.TemporaryDirectory(dir=root) as staging:
        folder=Path(staging)
        for title,df in [('paired_summary',summary),('paired_seeds',pairs),('checkpoints',chosen),
                         ('learning_seeds',frame),('learning_curve',curve),('validation_paired',val)]:
            df.to_csv(folder/f'{title}.csv',index=False,na_rep='NA')
        learning_plots(folder,frame,curve)
        for contrast,(ref,candidate) in zip(all_stats,comparisons):
            test_plot(folder,contrast,ref,candidate)
        workbook(folder,{'测试配对汇总':summary,'逐种子变化':pairs,'所选检查点':chosen,
                         '验证所选与末次':val,'历史均值':curve})
        out.mkdir(exist_ok=True)
        for f in folder.iterdir():f.replace(out/f.name)
    print(f'PASS {len(chosen)} matched training runs, {len(pairs)} paired metric records. Output {out}')


if __name__=='__main__':
    main()
