"""Offline, paired readout for four identical policies acting independently.

No decisions are reconstructed from the report. The only use of future runtime
is for the reference-workload denominator and retrospective accounting.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from arena_v5.analyze import W
from arena_v5.recent.report import NAMES, summarize


STAGES = dict(control='原架构', reserve='仅资源预留', quota='仅接单额度', batch='仅联合排程',
              rq='预留＋额度', rb='预留＋排程', qb='额度＋排程', full='三项同时启用')
METHODS = ['markup','park','ewa','fp']
WINDOWS = {name:f'{name.split()[0].lower()}_{off}' for off,name in W.items()}
ID = ['window', 'seed', 'method', 'stage']
MAIN = ('profit delivery_cost coverage gpu_util trades peak planned_overload '
        'actual_overload').split()
DELTA = MAIN + ('profit_total busy_h ontime_h ontime unstarted ask bid_count multi '
                'multi_of_all traded_h fines electricity backup_mwh').split()
SITE = ('profit gpu_util orders bid_count buy_n sell_n sell_h buy_h revenue sold bought '
        'electricity fines transfer auction credit_out credit_in coverage ontime').split()
CHANGES = ('reassigned_pct shifted_pct behind_start_pct changed_status_pct '
           'relocated_pct quarter_changed_pct net_busy_h abs_site_h').split()


def behavior(j, busy, ref, base):
    """Distinguish changes of destination, actual execution and total occupied hours."""
    pd.testing.assert_index_equal(j.index, ref.index)
    started = j.start.notna()
    both = started & ref.start.notna()
    changed = j.executor != ref.executor
    moved = (j.start - ref.start).abs() >= 1/60 - 1e-9
    site = busy-base
    return dict(
        reassigned_pct=100*changed.mean(), shifted_pct=100*moved[both].mean(),
        behind_start_pct=100*(started != ref.start.notna()).mean(),
        changed_status_pct=100*(j.status != ref.status).mean(),
        relocated_pct=100*changed[both].mean(),
        quarter_changed_pct=100*(np.abs(site).max(axis=1)>1e-7).mean(),
        net_busy_h=site.sum(), abs_site_h=np.abs(site).sum())


def paired(raw, on, cols, reference, intervention='stage'):
    base = raw.loc[raw[intervention].eq(reference)].set_index(on, verify_integrity=True)
    other = raw.loc[raw[intervention].ne(reference)].copy()
    match = base.loc[pd.MultiIndex.from_frame(other[on])]
    result = other[on+[intervention]].copy()
    result[cols] = other[cols].astype(float).to_numpy()-match[cols].astype(float).to_numpy()
    return result


def groups(raw, cols, extra=(), ci=False):
    """Two weeks have equal weight within a seed, never ten independent samples."""
    by = ['method','stage',*extra]
    week = summarize(raw, ['window',*by], cols, ci)
    runs = raw.assign(dataset=raw.window.str.split().str[0]).groupby(
        ['dataset','seed',*by], sort=False)
    if not runs.window.nunique().eq(2).all():
        raise ValueError('Expected two windows in each dataset')
    weekly = runs[cols].mean().where(runs[cols].count().eq(2))
    dataset = summarize(weekly.reset_index(), ['dataset',*by], cols, ci)
    return week, dataset


def aggregate(m, s, ref):
    if m.duplicated(ID).any() or s.duplicated(ID+['dc']).any():
        raise ValueError('Duplicate experiment key')
    if not m.groupby(['window','seed']).size().eq(len(m.method.unique())*len(m.stage.unique())).all():
        raise ValueError('Incomplete strategy-by-stage table')
    market_delta = paired(m, ['window','seed','method'], DELTA, ref)
    policy_delta = paired(m, ['window','seed','stage'], DELTA, 'markup', 'method')
    center_delta = paired(s, ['window','seed','method','dc'], SITE, ref)
    np.testing.assert_allclose(
        center_delta.profit, center_delta.revenue + center_delta.sold + center_delta.credit_in -
        center_delta.bought - center_delta.credit_out - center_delta.electricity - center_delta.fines -
        center_delta.transfer - center_delta.auction, atol=1e-6)
    np.testing.assert_allclose(
        center_delta.groupby(ID).profit.mean(), market_delta.set_index(ID).sort_index().profit,
        atol=1e-6)
    np.testing.assert_allclose(m.net_busy_h, m.busy_h-m.set_index(['window','seed','method','stage']).busy_h
        .loc[pd.MultiIndex.from_frame(m[ID].assign(stage=ref))].to_numpy(),atol=1e-6)
    out = {}
    for key, raw, cols, site, interval in [
        ('market', m, list(m.columns.drop(ID)), (), False),
        ('center', s, list(s.columns.drop(ID+['dc'])), ('dc',), False),
        ('paired', market_delta, DELTA, (), True),
        ('vs_markup', policy_delta, DELTA, (), True),
        ('center_paired', center_delta, SITE, ('dc',), True),
    ]:
        out[key+'_seeds'] = raw
        out[key], out['datasets_'+key] = groups(raw, cols, site, interval)
    return out


LABEL = dict(reserve_blocks='预留拦截次数', quota_blocks='额度拦截次数', batch_moves='联合改期次数',
    batch_multi='多单改期批次', revisions='主动改期次数', dataset='数据集', window='窗口', method='报价方法', stage='经营决策', seed='种子', dc='中心',
    profit='每家利润 AUD', profit_total='合计利润 AUD', coverage='按时覆盖 %', gpu_util='GPU 利用率 %',
    delivery_cost='交付成本 AUD/卡时', peak='系统峰值 MW', planned_overload='计划越限 %',
    actual_overload='实际越限 %', trades='成交单', bid_count='有效报价数', multi='多方报价单',
    multi_of_all='多方报价占比 %', traded_h='成交参考卡时', ask='询价单',
    jobs='订单数', ontime='按时单率 %', ontime_h='按时参考卡时', unstarted='未启动数',
    busy_h='实际占用卡时', sell_h='承接卡时', buy_h='发包卡时', orders='签约单',
    gpus='GPU 数', sell_n='承接单', buy_n='发包单', unit_win='成交均价', win_pct='中标率 %',
    revenue='客户收入', sold='承接收入', bought='外包付款', electricity='电费', credit_in='收赔款',
    credit_out='付赔款', transfer='传输费', auction='询价费', fines='对客罚金', energy='中心用电 MWh',
    backup_mwh='备用发电 MWh', dc_peak='算力峰值 MW', max_line='线路最高负载 %',
    pre_exceed='调度前越限时段 %', post_exceed='调度后越限时段 %', actual_before='实测调度前越限 %',
    participants='有报名单', offered='有报价单', timely_trades='成交且按时单', late='迟交单',
    terminated='终止单', unit_bid='报价均价', trade_per_ask='成交占询价 %', reference_h='参考卡时',
    reassigned_pct='指派改变 %', shifted_pct='开工变化 ≥1分 %', behind_start_pct='仅一组启动 %',
    changed_status_pct='履约变化 %', relocated_pct='实际换站 %', quarter_changed_pct='占用改变时段 %',
    net_busy_h='占用净差 卡时', abs_site_h='站点逐时绝对差 卡时')


def view(frame, cols, stages, mode='', site=False):
    fields = cols.split() if isinstance(cols, str) else cols
    df = frame[fields].copy()
    if 'stage' in df:
        df['stage'] = df.stage.map(stages)
    if 'method' in df:
        df['method'] = df.method.replace(NAMES)
    if 'dc' in df:
        df['dc'] = 'DC'+df.dc.astype(str)
    labels = dict(LABEL)
    if site:
        labels['profit'] = '本站利润 AUD'
    def title(col):
        if col in labels and (not mode or col in ID+['dc','dataset']):
            return labels[col]
        for suff, tag in (('_sd','标准差'),('_lo','下界'),('_hi','上界'),('','')):
            if col.endswith(suff):
                s = labels[col.removesuffix(suff)]
                if mode:
                    s = s.replace(' %',' pp')
                return (s+' '+mode+tag).strip()
    df.columns = [title(col) for col in fields]
    return df


def notes(stages):
    return pd.DataFrame([
        ('方法', '四家独立决策，采用同一报价方法和经营规则。每家利润为同一路径四家经营利润的均值。'),
        *[(s, name) for s, name in stages.items()],
        ('配对', '同一方法、同一周、同一种子下，各实验组减去'+next(iter(stages.values()))+'。百分比之差以百分点 pp 计。'),
        ('汇总', '每个数据集两个窗口等权，先在各自种子内求周均，再取五个种子的均值和样本标准差。周均比率不合并分母。'),
        ('区间', '每项配对差值使用双侧 95% t 区间，未校正多重比较。反映固定窗口中的种子波动，不能外推为跨周置信区间。'),
        ('报价方法差值', '同一周、种子与经营规则下，指定报价方法减去固定加价 25%。只看四家同时切换，不代表单个中心的偏离收益。'),
        ('规则触发', '预留和额度拦截按候选报价被限制的次数计，两个条件可重叠。联合改期按任务次计，同一任务可多次改期。'),
        ('样本', '按正式周到达时刻归属，预热订单不算作新订单。参考卡时用实际需求时长乘申请 GPU 数，包含未启动和终止单。'),
        ('经营利润', '单位 AUD。客户收入加承接收入和收到的赔款，减外包付款、支付的赔款、电费、对客罚金、传输费与询价费。'),
        ('成本与覆盖', '正式周和清尾电费及外部传输费之和除以按时卡时，单位 AUD/GPU·h。按时覆盖按参考卡时加权，中心按签约方计。'),
        ('GPU 利用率', '正式周实际占用 GPU·h 除以 GPU 总数与 168 小时的乘积，含从预热跨入的任务，不含清尾。'),
        ('成交', '签约计一次，不保证最终付费。成交均价单位为 AUD/合同 GPU·h，条件中标率分母为本站有效报价次数。'),
        ('峰值', '正式周 672 个 15 分钟时段中，外部基础负荷与四家实际功率之和的最大值。'),
        ('越限', '37 条线路 × 672 时段。计划采用每刻钟期初预约与相同外部负荷、调度前潮流。实际采用实测负荷及调度后潮流。'),
        ('越限时段', '至少一条线路负载率大于 100.000001% 的时段占比。与逐条线路统计的越限率分母不同。'),
        ('执行差异', '指派改变、仅一组启动和履约状态改变均按全部到达单计算。实际换站、开工相差至少一分钟仅看两组均启动的订单。'),
        ('占用差异', '逐站逐刻钟的占用卡时差取绝对值再合计，反映时空变动规模，可能两端重复计量。净差保留正负。'),
        ('缺失', '分母为零时为 NA。CSV 保留未舍入数值，各表 *_sd 为标准差，*_nobs 为有效种子数。'),
    ], columns=['项目','说明'])


def workbook(frames, stages, path):
    from openpyxl import load_workbook
    small = ['dataset','stage','method']
    per = ['window','stage','method']
    paired_cols = [v+tail for v in ('profit','coverage','gpu_util','trades','delivery_cost')
                   for tail in ('','_sd','_lo','_hi')]
    main = [v+tail for v in MAIN for tail in ('','_sd')]
    site = 'orders gpus profit profit_sd gpu_util coverage ontime buy_n sell_n bid_count win_pct unit_win revenue sold bought credit_in credit_out electricity fines transfer auction'.split()
    sheets = {'周均主表':view(frames['datasets_market'], small+main, stages),
              '经营变化':view(frames['datasets_paired'],small+paired_cols,stages,'差'),
              '逐单变化比例':view(frames['datasets_market'], small+CHANGES+['busy_h','gpu_util'],stages),
              '规则触发':view(frames['datasets_market'],small+'reserve_blocks quota_blocks batch_moves batch_multi revisions ask bid_count multi trades'.split(),stages),
              '报价方法差值':view(frames['datasets_vs_markup'],small+paired_cols,stages,'差'),
              '中心账本':view(frames['datasets_center'],small+['dc']+site,stages,site=True),
              '中心配对':view(frames['datasets_center_paired'],small+['dc']+paired_cols[:4]+[
                  'gpu_util','coverage','buy_n','sell_n','electricity','fines','sold','bought'],stages,'差',True),
              '逐周主表':view(frames['market'],per+main,stages),
              '逐周配对':view(frames['paired'],per+paired_cols,stages,'差'),
              '逐周中心':view(frames['center'],per+['dc']+site,stages,site=True),
              '市场与履约':view(frames['market'],per+(
                  'jobs ask participants offered bid_count multi multi_of_all trades timely_trades trade_per_ask '
                  'unit_bid unit_win late terminated unstarted ontime').split(),stages),
              '电网':view(frames['market'],per+(
                  'peak dc_peak energy electricity backup_mwh planned_overload actual_before actual_overload '
                  'pre_exceed post_exceed max_line').split(),stages),
              '逐种子主表':view(frames['market_seeds'],per+['seed']+MAIN+CHANGES,stages),
              '统计口径':notes(stages)}
    with pd.ExcelWriter(path, engine='xlsxwriter') as writer:
        wb=writer.book
        header=wb.add_format(dict(bold=True, font_color='white', bg_color='#133B52',
                                  align='center', valign='vcenter', text_wrap=True))
        text=wb.add_format({'text_wrap':True,'valign':'vcenter'})
        formats={d:wb.add_format({'num_format':'#,##0.'+'0'*d+';[Red](#,##0.'+'0'*d+')'}) for d in (2,4)}
        for title, frame in sheets.items():
            frame.to_excel(writer,sheet_name=title,header=False,startrow=1,index=False,na_rep='NA')
            sh=writer.sheets[title]
            sh.hide_gridlines(2)
            sh.set_row(0,36)
            sh.write_row(0,0,list(frame.columns),header)
            if title=='统计口径':
                sh.freeze_panes(1,1)
                sh.set_column(0,0,23)
                sh.set_column(1,1,108,text)
                for row in range(1,len(frame)+1):
                    sh.set_row(row,33)
                continue
            sh.freeze_panes(1,3)
            sh.autofilter(0,0,len(frame),len(frame.columns)-1)
            for k,c in enumerate(frame.columns):
                digits=4 if any(v in c for v in ['成本','越限','MW','均价']) else 2
                width=21 if k<3 or len(c)>9 else 15
                sh.set_column(k,k,width,None if k<3 or c in ['种子','中心'] else formats[digits])
            sh.conditional_format(1,0,len(frame),len(frame.columns)-1,
                dict(type='formula',criteria='=MOD(ROW(),2)=0',format=wb.add_format({'bg_color':'#EEF5F7'})))
    check=load_workbook(path,read_only=True)
    try:
        for title, frame in sheets.items():
            if check[title].max_row!=len(frame)+1 or check[title].max_column!=len(frame.columns):
                raise ValueError('Workbook row or column mismatch in '+title)
    finally:
        check.close()


def path_effects(task):
    run, window, seed, method, stages = task
    rows=[]
    for stage in stages:
        directory=run/stage/WINDOWS[window]/str(seed)/method
        jobs=pd.read_parquet(directory/'jobs.parquet',
            columns=['job_id','arrival','owner','actual','gpu_count','executor','start','status'])
        j=jobs.loc[jobs.arrival.ge(0)].set_index('job_id',verify_integrity=True).sort_index()
        busy_cols=[f'busy_h{i}' for i in range(1,5)]
        grid=pd.read_parquet(directory/'grid.parquet',columns=['q',*busy_cols])
        grid=grid.loc[grid.q.between(0,671)].set_index('q')
        np.testing.assert_array_equal(grid.index, np.arange(672))
        busy=grid[busy_cols].to_numpy()
        if stage=='control':
            ref, base=j,busy
        else:
            frozen=['arrival','owner','actual','gpu_count']
            pd.testing.assert_frame_equal(j[frozen],ref[frozen],check_exact=True)
        rows.append(dict(window=window, seed=seed, method=method, stage=stage,
                         busy_h=busy.sum(), seen=len(j), **behavior(j,busy,ref,base)))
    return rows


def load(run,workers):
    def read(name):
        d=pd.read_csv(run/(name+'_seeds.csv')).rename(columns={'arm':'method'})
        return d.loc[d.method.isin(METHODS)].copy()

    m,s=read('market'),read('center')
    m=m.rename(columns={'measured_before_pct':'actual_before','measured_after_pct':'actual_overload'})
    stages={k:v for k,v in STAGES.items() if k in set(m.stage)}
    if set(stages) not in (set(STAGES),{'control','reserve','quota','batch','full'}):
        raise ValueError(f'Unexpected stage selection {set(m.stage)}')
    dims=[list(WINDOWS),list(range(101,106)),METHODS,list(stages)]
    def align(data, extra=(), names=()):
        ix=pd.MultiIndex.from_product(dims+list(extra),names=ID+list(names))
        data=data.set_index(ID+list(names),verify_integrity=True)
        pd.testing.assert_index_equal(ix.sort_values(),data.index.sort_values())
        return data.reindex(ix).reset_index()

    m,s=align(m),align(s,([1,2,3,4],),('dc',))
    if m[MAIN].isna().any().any():
        raise ValueError('Missing main metric')
    tasks=[(run, w, q, a, list(stages)) for w in dims[0] for q in dims[1] for a in METHODS]
    with ProcessPoolExecutor(workers) as pool:
        effects=pd.DataFrame([r for batch in pool.map(path_effects,tasks) for r in batch])
    m=m.merge(effects,on=ID,validate='1:1')
    np.testing.assert_array_equal(m.pop('seen'), m.jobs)
    totals=s.groupby(ID)[['gpus','profit','sell_n','buy_n','sold','bought']].sum()
    x=m.set_index(ID).sort_index()
    np.testing.assert_allclose(100*x.busy_h/(168*totals.gpus), x.gpu_util, atol=1e-8)
    np.testing.assert_allclose(totals.profit, x.profit_total, atol=1e-6)
    np.testing.assert_allclose(totals.sold, totals.bought, atol=1e-6)
    for col in ['sell_n','buy_n']:
        np.testing.assert_array_equal(totals[col], x.trades)
    return aggregate(m,s,'control'),stages


def charts(f,stages,out):
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for weight in [400,700]:
        path=Path(__file__).resolve().parents[1]/'shared_grid/fonts'/f'noto{weight}.ttf'
        font_manager.fontManager.addfont(str(path))
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(path)).get_name(),
                         'axes.unicode_minus':False, 'font.size':10, 'axes.spines.top':False,
                         'axes.spines.right':False, 'axes.spines.left':False, 'axes.spines.bottom':False,
                         'axes.grid':False, 'axes.titlelocation':'left'})
    colors=['#176E8E','#C47622','#71843B','#84549B']
    order=list(stages)
    stage_titles=['原架构','预留','额度','排程','预留+额度','预留+排程','额度+排程','全部']
    short=dict(zip(STAGES,stage_titles))
    charts=[('profit','每家经营利润  ·  AUD'),('trades','成交笔数'),
            ('coverage','按时工作量覆盖率  ·  %'),('gpu_util','GPU 利用率  ·  %'),
            ('planned_overload','滚动计划线路越限率  ·  %'),('delivery_cost','单位交付成本  ·  AUD/GPU·h')]
    out.mkdir(exist_ok=True)
    for ds,d in f['datasets_market'].groupby('dataset',sort=False):
        fig, axes=plt.subplots(3,2,figsize=(14,10))
        fig.subplots_adjust(left=.07,right=.98,bottom=.10,top=.84,hspace=.55,wspace=.19)
        fig.text(.055,.941,f'{ds}    经营决策对市场的影响', fontsize=19,weight='bold',color='#163447')
        fig.text(.055,.90,'四家中心独立运行同一种报价策略，点为两周等权、五个种子的周均值，竖线为种子间样本标准差。',color='#516779',fontsize=11)
        for ax,(col,title) in zip(axes.flat,charts):
            ax.set_axisbelow(True)
            ax.yaxis.grid(color='#E3EBF1')
            ax.tick_params(colors='#516779',length=0,pad=5)
            ax.ticklabel_format(axis='y',style='plain',useOffset=False)
            ax.set_title(title,pad=9,weight='bold',color='#163447',fontsize=12)
            ax.set_xticks(np.arange(len(order)),[short[s] for s in order],fontsize=9)
            ax.set_xlim(-.55,len(order)-.45)
            for i,method in enumerate(METHODS):
                t=d.loc[d.method.eq(method)].set_index('stage').reindex(order)
                pos=np.arange(len(order))+(i-1.5)*.17
                ax.errorbar(pos,t[col],yerr=t[col+'_sd'],fmt='o',ms=5,capsize=2.5,
                            color=colors[i],lw=1.25,label=NAMES[method])
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.51,.011),
                   ncol=4,frameon=False,fontsize=11)
        fig.savefig(out/f'{ds.lower()}.png',dpi=155)
        plt.close(fig)


def markdown(f, stages, path):
    def table(head,rows):
        return '\n'.join(['| '+' | '.join(head)+' |','|:---|'+'---:|'*(len(head)-1),
                          *('| '+' | '.join(row)+' |' for row in rows)])

    def effect(r,col):
        return f'{r[col]:+.2f} [{r[col+"_lo"]:+.2f}, {r[col+"_hi"]:+.2f}]'

    def stats(t):
        return table(['报价方法','经营规则','每家利润 AUD','成本 AUD/卡时','按时覆盖 %','GPU 利用率 %',
                      '成交笔数','峰值 MW','计划越限 %','实际越限 %'],
            ([NAMES[r.method],stages[r.stage]]+
             [f'{r[k]:.{d}f} ± {r[k+"_sd"]:.{d}f}' for k,d in zip(MAIN,[2,4,2,2,1,4,3,3])]
             for _,r in t.iterrows()))

    lines=['# 经营决策的配对实验',
           'D 组按订单数尽量均分。四家独立决策，使用同一报价方法。每个数据集取两个窗口的等权周均，先在同一种子内配对，再对 101–105 五个种子统计。'
           '差值方括号为双侧 95% t 区间，仅反映指定窗口的种子波动。原始水平报告均值 ± 样本标准差。',
           '## 先看固定加价 25% 时的变化',
           '以下只改变可用的经营决策。各组减去同一报价方法下的原架构。费用为 AUD，百分比之差为百分点。',
           table(['数据集','经营规则','每家利润差','成交差','覆盖差','利用率差'],
                 ([r.dataset,stages[r.stage]]+[effect(r,k) for k in ['profit','trades','coverage','gpu_util']]
                  for _,r in f['datasets_paired'].query("method == 'markup'").iterrows()))]
    for ds,m in f['datasets_market'].groupby('dataset',sort=False):
        only=m.loc[m.stage.eq('full')]
        p=f['datasets_paired'].query("dataset == @ds and stage == 'full'")
        lines+=['## '+ds+'  ·  三项同时启用',
                table(['报价方法','每家利润差 AUD','成交差','覆盖差 pp','利用率差 pp'],
                      ([NAMES[r.method]]+[effect(r,k) for k in ['profit','trades','coverage','gpu_util']]
                       for _,r in p.iterrows())),
                '### 实际执行发生了哪些变化',
                '每个报价方法与自身原架构对比。换站和开工变化以两组均已启动的订单为分母。'
                '占用绝对差按站点和 15 分钟分别取绝对值再求和，可能重复计量调出和调入。净差反映全周总占用变化。',
                table(['报价方法','实际换站 %','开工差 ≥1 分 %','仅一组启动 %','履约状态改变 %','占用改变时段 %','绝对差 卡时','净差 卡时'],
                    ([NAMES[r.method]]+[f'{r[k]:.2f}' for k in ['relocated_pct','shifted_pct','behind_start_pct',
                        'changed_status_pct','quarter_changed_pct','abs_site_h','net_busy_h']]
                        for _,r in only.iterrows())),
                '### 规则实际生效次数',
                '预留和额度按拦截潜在报名的次数统计，两个条件可同时触发。改期计任务次，同一任务可多次改期。',
                table(['报价方法','预留拦截','额度拦截','联合改期','多单改期批次','有效报价','成交'],
                    ([NAMES[r.method]]+[f'{r[k]:.1f}' for k in ['reserve_blocks','quota_blocks','batch_moves',
                       'batch_multi','bid_count','trades']] for _,r in only.iterrows())),
                f'![{ds} 周均结果](figures/{ds.lower()}.png)',
                '### 逐组周均结果',stats(m)]
    lines+=['## 口径与原始记录',
            '主表与中心账本见同目录 results.xlsx。tables 目录含逐种子、逐周与两周等权汇总。'
            'paired 比较同方法的不同经营规则，vs_markup 比较同规则的不同报价方法。'
            '本表只比较四家同时使用同一种策略的结果，不能据此判断一家单独换策略能否获益。',
            table(['项目','说明'], notes(stages).itertuples(index=False,name=None))]
    path.write_text('\n\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    a=parser.parse_args()
    frames,stages=load(a.run,a.workers)
    out=a.out
    out.mkdir(parents=True,exist_ok=True)
    tables=out/'tables'
    tables.mkdir(exist_ok=True)
    for key,frame in frames.items():
        frame.to_csv(tables/(key+'.csv'),index=False,na_rep='NA')
    workbook(frames,stages,out/'results.xlsx')
    charts(frames,stages,out/'figures')
    markdown(frames,stages,out/'RESULTS.md')
    print(f"Verified {len(frames['market_seeds'])} market paths, "
          f"{len(frames['center_seeds'])} center ledgers, {len(frames)} tables in {out}")


if __name__=='__main__':
    main()
