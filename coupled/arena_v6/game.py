"""Offline unilateral strategy diagnostics. No calls into the simulator or sellers."""
from pathlib import Path
from argparse import ArgumentParser
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.stats import t


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'arena_v5/interaction_audit/results/paired.csv'
PAIR = ['window', 'dc', 'seed']
INDEX = ['stage', *PAIR]
POLICIES = ['markup', 'fp']
THRESHOLDS = [0, 1, 5, 10]
EPS = 1e-7
STAGES = dict(control='原架构', reserve='资源预留', quota='接单额度', batch='任务排程',
              rq='预留＋额度', rb='预留＋排程', qb='额度＋排程', full='三项同时启用')


def read_cells(run):
    """Only the focal row of each asymmetric profile is a 1-vs-3 cell."""
    run_key = ['stage', 'window', 'seed', 'arm']
    arms = POLICIES + [f'{p}_dc{i}' for p in POLICIES for i in range(1, 5)]
    market = pd.read_csv(run / 'market_seeds.csv').query('arm in @arms')
    center = pd.read_csv(run / 'center_seeds.csv').query('arm in @arms')
    present = set(market.stage)
    if not {'control', 'full'} <= present <= STAGES.keys():
        raise ValueError(f'Unexpected stages {present}')
    stages = [s for s in STAGES if s in present]
    ref = pd.read_csv(ARCHIVE).set_index(PAIR).sort_index()
    windows = ref.index.get_level_values('window').unique()
    for frame, keys, dims in [(market, run_key, []), (center, run_key + ['dc'], [range(1, 5)])]:
        expected = pd.MultiIndex.from_product([stages, windows, range(101, 106), arms, *dims], names=keys)
        pd.testing.assert_index_equal(frame.set_index(keys).index.sort_values(), expected.sort_values())
    totals = center.groupby(run_key).profit.sum()
    np.testing.assert_allclose(totals, market.set_index(run_key).profit_total.sort_index(), atol=1e-7, rtol=0)
    # In a homogeneous run all four centers have the same policy, but different realized payoffs.
    suffix = '_dc' + center.dc.astype(str)
    c = center.loc[center.arm.isin(POLICIES) | (center.arm == 'fp' + suffix) | (center.arm == 'markup' + suffix)].copy()
    c['self_policy'] = c.arm.str.split('_').str[0]
    c['other_policy'] = np.where(c.arm.isin(POLICIES), c.self_policy, np.where(c.self_policy == 'fp', 'markup', 'fp'))
    c = c[run_key + ['dc', 'self_policy', 'other_policy', 'profit', 'sell_n', 'sold', 'electricity', 'fines',
                     'gpu_util', 'buy_n', 'bid_count']].rename(columns=dict(
        sell_n='sales', sold='revenue', electricity='power', fines='fine', gpu_util='own_util'))
    market = market[run_key + ['profit_total', 'ontime_h', 'coverage', 'trades', 'energy', 'gpu_util']].rename(
        columns=dict(profit_total='total', trades='trade_n', gpu_util='util'))
    cells = c.merge(market, on=run_key, validate='many_to_one')
    cells['others'] = cells.total - cells.profit
    if not np.isfinite(cells.select_dtypes('number')).all().all():
        raise ValueError('Missing or non-finite 2x2 payoff fields')
    return cells.sort_values(INDEX + ['other_policy', 'self_policy']), ref, stages


def pair_cells(cells, ref):
    m = cells.drop(columns='arm').set_index(INDEX + ['self_policy', 'other_policy']).sort_index()
    pieces = []
    for rival in POLICIES:
        fixed, fp = [m.xs((me, rival), level=['self_policy', 'other_policy']) for me in POLICIES]
        delta = fp - fixed
        np.testing.assert_allclose(delta.profit + delta.others, delta.total, atol=1e-7, rtol=0)
        pieces += [fixed.profit.rename('markup_vs_' + rival), fp.profit.rename('fp_vs_' + rival),
                   delta.add_suffix('_' + rival)]
    d = pd.concat(pieces, axis=1)
    d['interaction'] = d.profit_fp - d.profit_markup
    d['min_gap'] = d[['profit_fp', 'profit_markup']].abs().min(axis=1)
    for th in THRESHOLDS:
        d[f'flip_{th}'] = (d.profit_markup * d.profit_fp < 0) & d.min_gap.gt(max(EPS, th))
    d['flip'] = d.flip_0
    # Counterfactual regret after the *rivals* switch. No adjustment if the original choice tied.
    d['loss_to_fp'] = d.profit_fp.abs().where(d.flip, 0)
    d['loss_to_markup'] = d.profit_markup.abs().where(d.flip, 0)
    d['best_vs_markup'] = np.select([d.profit_markup > EPS, d.profit_markup < -EPS], ['fp', 'markup'], 'tie')
    d['best_vs_fp'] = np.select([d.profit_fp > EPS, d.profit_fp < -EPS], ['fp', 'markup'], 'tie')
    ctl = d.xs('control')
    columns = [k for k in ref.columns if not k.startswith('other_ask_flips')]
    pd.testing.assert_index_equal(ctl.index, ref.index)
    diff = (ctl[columns].astype(float) - ref[columns].astype(float)).abs().max()
    if diff.max() > EPS:
        raise ValueError(f'Control differs from V5\n{diff[diff > EPS]}')
    return d.reset_index(), diff.rename('max_absolute_error').rename_axis('field').reset_index()


def ci(v):
    """For a window, each observation is a seed-level mean over its four centers."""
    if len(v) != 5 or v.isna().any():
        raise ValueError('Incomplete five-seed contrast')
    half = t.ppf(.975, 4) * v.std(ddof=1) / np.sqrt(5)
    return dict(mean=v.mean(), sd=v.std(ddof=1), lo=v.mean()-half, hi=v.mean()+half)


def summarize(paired, stages):
    base = paired.query("stage == 'control'").set_index(PAIR)
    flips, effects, contrasts = [], [], []
    for stage in stages:
        p = paired.loc[paired.stage == stage].set_index(PAIR)
        for window, x in [('全部', p), *p.groupby(level='window')]:
            c = base.loc[x.index]
            key = dict(stage=stage, window=window, pairs=len(x))
            for h in THRESHOLDS:
                a, b = c[f'flip_{h}'], x[f'flip_{h}']
                flips.append(dict(**key, threshold=h, flipped=int(b.sum()), pct=100*b.mean(),
                                  kept=int((a & b).sum()), added=int((~a & b).sum()), lost=int((a & ~b).sum()),
                                  net=int(b.sum()-a.sum()), to_fp=int((b & (x.profit_fp > 0)).sum()),
                                  to_markup=int((b & (x.profit_fp < 0)).sum()),
                                  loss_to_fp=x.loc[b, 'loss_to_fp'].mean(),
                                  loss_to_markup=x.loc[b, 'loss_to_markup'].mean()))
            # Pooled counts are descriptive only. Never treat centers or windows as iid draws.
            if window == '全部':
                continue
            for rival in POLICIES:
                own, others = x['profit_'+rival], x['others_'+rival]
                effects.append(dict(**key, rival=rival, own=own.mean(), others=others.mean(),
                                    system=x['total_'+rival].mean(), own_abs=own.abs().mean(),
                                    others_abs=others.abs().mean(), conflicts=int(((own*others < 0)
                                    & (own.abs() > 1) & (others.abs() > 1)).sum()),
                                    util=x['util_'+rival].mean(), coverage=x['coverage_'+rival].mean(),
                                    trades=x['trade_n_'+rival].mean()))
            fields = ['interaction','loss_to_fp','loss_to_markup'] + [f'flip_{h}' for h in THRESHOLDS]
            fields += [f'{var}_{r}' for r in POLICIES for var in ['profit','others','total','util','coverage','trade_n']]
            for k in fields:
                scale = 100 if k.startswith('flip_') else 1
                seeds = x[k].groupby(level='seed').mean()*scale
                delta = seeds - c[k].groupby(level='seed').mean()*scale
                contrasts.append(dict(**key, metric=k, **ci(seeds), **{'diff_'+n:v for n,v in ci(delta).items()}))
    return pd.DataFrame(flips), pd.DataFrame(effects), pd.DataFrame(contrasts)


def stability(d):
    """Distinguish individual-trace reversals from consistent changes across the five seeds."""
    rows = []
    for (stage, window, dc), x in d.groupby(['stage', 'window', 'dc'], sort=False):
        m, f = ci(x.profit_markup), ci(x.profit_fp)
        mean_flip = m['mean']*f['mean'] < 0 and min(abs(m['mean']), abs(f['mean'])) > EPS
        rows.append(dict(stage=stage, window=window, dc=dc, profit_markup=m['mean'], m_lo=m['lo'], m_hi=m['hi'],
                         profit_fp=f['mean'], f_lo=f['lo'], f_hi=f['hi'], mean_flip=mean_flip,
                         seed_flips=x.flip.sum(), robust_seeds=x.flip_5.sum(),
                         same_direction=bool(x.flip.all() and (x.profit_fp > 0).nunique() == 1),
                         separated=bool((m['lo'] > EPS and f['hi'] < -EPS) or
                                        (m['hi'] < -EPS and f['lo'] > EPS))))
    return pd.DataFrame(rows)


def plot(out, d, flips, stages):
    from matplotlib import pyplot as plt
    from matplotlib import font_manager
    for weight in [400, 700]:
        font_manager.fontManager.addfont(ROOT / f'shared_grid/fonts/noto{weight}.ttf')
    font = font_manager.FontProperties(fname=ROOT / 'shared_grid/fonts/noto400.ttf').get_name()
    ink, blue, teal, gold = '#182e47', '#2b609c', '#087c77', '#c85425'
    with plt.rc_context({'font.family': font, 'axes.unicode_minus': False, 'text.color': ink,
                         'axes.labelcolor': ink, 'xtick.color': ink, 'ytick.color': ink}):
        fig = plt.figure(figsize=(13.6, 6.6))
        gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1, 1], left=.1, right=.97, top=.76, bottom=.23, wspace=.28)
        fig.text(.03, .91, '对手改变策略，哪种卖方策略更赚钱？', fontsize=20, weight='bold')
        fig.text(.03, .85, '目标中心分别采用固定加价 25% 和 FP，另外三家同步换策略。每个点对应一个中心、一个窗口和一个种子。', fontsize=12)
        ax = fig.add_subplot(gs[0])
        counts = flips[flips.window.eq('全部')].pivot(index='stage', columns='threshold', values='flipped').loc[stages]
        y = np.arange(len(counts))
        ax.barh(y, counts[0], color='#cdd9e6', label='所有反转')
        ax.barh(y, counts[5], color=gold, label='两侧利润差均超 5 AUD')
        for i, row in enumerate(counts.to_dict('records')):
            ax.text(row[0]+.3, i, str(row[0]), va='center', fontsize=10)
            if row[5]:
                ax.text(row[5]/2, i, str(row[5]), va='center', ha='center', color='white', fontsize=10)
        ax.set_yticks(y, [STAGES[s] for s in stages], fontsize=10)
        ax.invert_yaxis()
        ax.set_xlim(0, max(counts[0].max(), 1)*1.18)
        ax.set_title('较优策略发生反转的组数  /  80', fontsize=12, pad=13)
        ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(.43,-.075), ncol=2, fontsize=9)
        ax.spines[['right','top','left']].set_visible(False)
        lim = 1.07*d.loc[d.stage.isin(['control', 'full']), ['profit_markup','profit_fp']].abs().max().max()
        for i, stage in enumerate(['control', 'full']):
            ax = fig.add_subplot(gs[i+1])
            a = d.loc[d.stage.eq(stage)].sort_values('flip_5')
            ax.fill_between([-lim,0], 0, lim, color='#fff2e8')
            ax.fill_between([0,lim], -lim, 0, color='#fff2e8')
            ax.axhline(0, color='#748698', lw=.9)
            ax.axvline(0, color='#748698', lw=.9)
            ax.scatter(a.profit_markup, a.profit_fp, s=30, c=np.where(a.flip_5, gold, np.where(a.flip, teal, blue)),
                       alpha=.8, edgecolors='white', linewidths=.5)
            ax.set(xlim=(-lim,lim), ylim=(-lim,lim), xlabel='对手均加价时 FP 增益（AUD）')
            ax.set_title(STAGES[stage] + f'   ·   {a.flip.sum()} 组反转', fontsize=12, pad=13)
            ax.spines[:].set_color('#d4dee5')
            if i==0:
                ax.set_ylabel('对手均用 FP 时 FP 增益（AUD）')
        fig.text(.03, .09, '增益为目标中心使用 FP 的周利润减去固定加价周利润。左上、右下浅色区表示排序反转，橙点为两侧差额均超过 5 AUD 的反转。', fontsize=10)
        fig.text(.03, .04, '4 个窗口 × 5 个种子 × 4 家中心。共享轨迹的比较相互关联。图中仅比较两种策略，不能推断任意策略的最优性。', fontsize=10)
        fig.savefig(out / 'game.png', dpi=175)
        plt.close(fig)


def workbook(out, d, flips, effects, contrasts, stable):
    from openpyxl import load_workbook

    labels = dict(stage='实验组',window='数据窗口',dc='目标中心',seed='种子',pairs='配对数',
                  threshold='双侧门槛 AUD',flipped='排序反转数',pct='反转占比 %',kept='原有反转保留',
                  added='新增反转', lost='原有反转消失', net='反转净增',
                  to_fp='加价转 FP',to_markup='FP 转加价',loss_to_fp='沿用旧选择损失 AUD',loss_to_markup='反向损失 AUD',
                  rival='对手策略',own='本中心 Δ利润',others='其余三家 Δ利润合计',system='全市场 Δ利润',
                  own_abs='自身 |Δ利润| 均值',others_abs='其余三家 |Δ合计| 均值',
                  conflicts='利益方向相反组数',util='Δ利用率 pp',coverage='Δ覆盖率 pp',trades='Δ成交量 单',
                  markup_vs_markup='加价对加价',fp_vs_markup='FP 对加价',markup_vs_fp='加价对 FP',fp_vs_fp='FP 对 FP',
                  profit_markup='对手加价时 FP 增益',profit_fp='对手 FP 时 FP 增益',interaction='增益之差',
                  min_gap='两侧最小差额',flip='反转',best_vs_markup='原较优选择',best_vs_fp='新较优选择',
                  m_lo='对手加价时下界', m_hi='对手加价时上界', f_lo='对手 FP 时下界', f_hi='对手 FP 时上界',
                  mean_flip='均值反转', seed_flips='反转种子数', robust_seeds='双侧超 5 AUD 种子数',
                  same_direction='五种子同向反转', separated='两区间分居零两侧',
                  metric='指标',mean='均值',sd='种子标准差',lo='均值 95% 下界',hi='均值 95% 上界',
                  diff_mean='相比原架构均差',diff_sd='差值标准差',diff_lo='差值 95% 下界',diff_hi='差值 95% 上界')
    notes = [
        ('范围','两个数据集各 2 周，每周 5 个种子，每个种子轮换 4 个目标中心。每组用四种组合的整周实际结算利润。'),
        ('如何读图','每个目标中心各跑固定加价 25% 和 FP 两种卖方策略。对手三家要么全用固定加价，要么全用 FP。'),
        ('反转','目标中心 FP 利润减去固定加价利润。对手换策略前后，这个差额符号相反且两边绝对值均严格超过门槛。'),
        ('门槛','0 档排除绝对差额不超过 0.0000001 AUD 的平局。1、5、10 AUD 为周利润敏感性门槛。'),
        ('变化','新增和消失均以原架构的同窗口、同种子、同中心为基准。保留仅判断两次都反转，不要求方向相同。'),
        ('沿用旧选择损失','对手从固定加价切换到 FP 后，沿用原先较优策略相对切换后较优策略少赚的 AUD。反向损失对调两种对手。'),
        ('统计范围','反转表中的损失只对该门槛下的反转组取均值。逐对和区间表包括未反转组，平局和未反转损失按零计。'),
        ('单方变化','固定对手，将目标中心由加价改为 FP。分别列本中心、其余三家合计及全市场周利润变化。冲突要求前两项异号且均超过 1 AUD。'),
        ('区间','每周先对同一种子下四个目标中心等权平均，再对 5 个种子计算 t 区间。反转率使用百分点，未截断区间边界。'),
        ('跨种子稳定性','同一周和同一中心分别看五种子均值、是否五次都向同一方向反转，以及两条未校正的 95% 区间是否分别落在零的两侧。只作描述。'),
        ('限制','共用轨迹和同质局，不将 80 组当作独立样本。全周策略反转仅说明事后相对利润有变化，不能证明在线可预知、均衡或普适优势。'),
        ('实验组','预留约束卖方新承诺，额度按 4 小时服务段限制预计外售卡时，排程每小时允许联合重排至多 6 笔本地待执行订单。')]
    names = {'markup':'固定加价','fp':'FP','tie':'平局'}
    def display(frame):
        v = frame.copy()
        v['stage'] = v.stage.map(STAGES)
        for k in ['rival', 'best_vs_markup', 'best_vs_fp']:
            if k in v:
                v[k] = v[k].map(names)
        if 'metric' in v:
            v['metric'] = v.metric.map({**labels, **{f'flip_{h}':f'反转率 >{h} AUD (%)' for h in THRESHOLDS}})
        return v.rename(columns=labels)
    cols = 'stage window dc seed markup_vs_markup fp_vs_markup markup_vs_fp fp_vs_fp profit_markup profit_fp interaction flip min_gap best_vs_markup best_vs_fp loss_to_fp loss_to_markup'.split()
    intervals = contrasts[contrasts.metric.isin(['interaction','loss_to_fp','loss_to_markup','profit_fp','profit_markup'] + [f'flip_{h}' for h in THRESHOLDS])]
    sheets = {'读表说明':pd.DataFrame(notes,columns=['主题','口径']),
              '全窗口反转':display(flips[flips.window.eq('全部')].sort_values('threshold', kind='stable')),
              '各窗口反转':display(flips[flips.window.ne('全部')]),
              '本中心换策略':display(effects), '跨种子稳定性':display(stable),
              '反转案例':display(d.loc[d.flip,cols].sort_values('min_gap',ascending=False)),
              '逐对收益':display(d[cols]), '配对区间':display(intervals)}
    path = out / 'game.xlsx'
    with pd.ExcelWriter(path,engine='xlsxwriter') as writer:
        book = writer.book
        hdr = book.add_format({'bg_color':'#183552','font_color':'white','bold':True,'valign':'vcenter'})
        num = book.add_format({'num_format':'#,##0.0000;[Red]-#,##0.0000;0'})
        note = book.add_format({'text_wrap':True,'valign':'vcenter'})
        for title, frame in sheets.items():
            frame.to_excel(writer,index=False,sheet_name=title,header=False,startrow=1,na_rep='NA')
            w = writer.sheets[title]
            w.write_row(0,0,list(frame.columns),hdr)
            w.set_row(0,26)
            w.freeze_panes(1,2 if title!='读表说明' else 1)
            if title=='读表说明':
                w.set_column(0,0,25)
                w.set_column(1,1,110,note)
                for i in range(len(frame)):
                    w.set_row(i+1,40)
            else:
                w.autofilter(0,0,len(frame),len(frame.columns)-1)
                for k, col in enumerate(frame):
                    w.set_column(k,k,max(17,len(col)*2+6),num if frame[col].dtype.kind=='f' else None)
    wb = load_workbook(path, read_only=True)
    if [(sh.title,sh.max_row) for sh in wb] != [(title,len(frame)+1) for title,frame in sheets.items()]:
        raise ValueError('Incomplete game workbook')
    wb.close()


def main(run, out):
    cells, ref, stages = read_cells(run)
    d, check = pair_cells(cells, ref)
    flips, effects, contrasts = summarize(d, stages)
    stable = stability(d)
    out.mkdir(parents=True, exist_ok=False)
    for k, frame in dict(payoffs=cells, paired=d, flips=flips, effects=effects, seed_stability=stable, stages_vs_control=contrasts, v5_check=check).items():
        frame.to_csv(out / (k+'.csv'), index=False)
    plot(out,d,flips,stages)
    workbook(out,d,flips,effects,contrasts,stable)
    counts = flips.loc[flips.window=='全部'].pivot(index='stage',columns='threshold',values='flipped').loc[stages]
    hashes = {str(p.resolve()):sha256(p.read_bytes()).hexdigest() for p in (ARCHIVE,run/'center_seeds.csv',run/'market_seeds.csv')}
    (out/'verified.json').write_text(json.dumps(dict(v5_max_error=check.max_absolute_error.max(),
        input_sha256=hashes, stages=stages, cells=len(cells), pairs=len(d), thresholds=THRESHOLDS), indent=2))
    print(counts.to_string())


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('out',type=Path)
    args = p.parse_args()
    main(args.run, args.out)
