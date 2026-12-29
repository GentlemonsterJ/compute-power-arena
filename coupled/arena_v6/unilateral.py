"""Offline 2x2 audit of a single center changing operating rules, all sellers at cost +25%."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .game import EPS, THRESHOLDS, STAGES, ci


KEY = ['stage', 'window', 'seed', 'arm']
PAIR = ['stage', 'window', 'seed', 'dc']
STEPS = ['reserve', 'quota', 'batch', 'full']
WINDOWS = ['Kestrel W1', 'Kestrel W2', 'Alibaba W1', 'Alibaba W2']
ARMS = [f'{group}_dc{i}' for group in ['rights','others'] for i in range(1,5)]
OUTCOMES = ['own', 'others', 'system', 'own_coverage', 'other_coverage', 'coverage',
            'own_util', 'other_util', 'util', 'sales', 'other_sales', 'trades',
            'buy_n', 'bid_count', 'sell_h', 'sold', 'bought', 'fines', 'electricity']


def read_group(root, solo):
    """Validate the entire 4-center ledger before selecting the focal agent."""
    stages, arms = (STEPS, ARMS) if solo else (['control', *STEPS], ['markup'])
    frames = []
    for kind in ['market', 'center']:
        raw = pd.read_csv(root / f'{kind}_seeds.csv')
        frame = raw[raw.stage.isin(stages) & raw.arm.isin(arms)].copy()
        keys = KEY + (['dc'] if kind == 'center' else [])
        dims = [stages, WINDOWS, range(101,106), arms] + ([range(1,5)] if kind == 'center' else [])
        expected = pd.MultiIndex.from_product(dims, names=keys)
        pd.testing.assert_index_equal(frame.set_index(keys).index.sort_values(), expected.sort_values())
        frames.append(frame)
    m, c = frames
    c['busy'] = c.gpus*c.gpu_util/100
    c['timely'] = c.reference_h*c.coverage/100
    totals = c.groupby(KEY)[['busy','gpus','timely','profit','buy_n','sell_n','reference_h','orders']].sum()
    market = m.set_index(KEY).sort_index()
    lhs = totals[['orders','profit','sell_n','buy_n','reference_h','timely']].to_numpy()
    rhs = market[['jobs','profit_total','trades','trades','reference_h','ontime_h']].to_numpy()
    np.testing.assert_allclose(lhs, rhs, rtol=0, atol=EPS)
    np.testing.assert_allclose(100*totals.busy/totals.gpus, market.gpu_util, atol=EPS)
    np.testing.assert_allclose(100*totals.timely/totals.reference_h, market.coverage, atol=EPS)
    if solo:
        c = c[c.dc.eq(c.arm.str[-1].astype(int))]
    c = c.merge(totals[['gpus','reference_h']].add_prefix('all_').reset_index(), on=KEY, validate='many_to_one')
    totals = m[KEY + ['profit_total','coverage','gpu_util','trades','ontime_h']].rename(
        columns={'profit_total':'system', 'gpu_util':'util'})
    c = c.rename(columns={'profit':'own','gpu_util':'own_util','coverage':'own_coverage','sell_n':'sales'})
    c = c.merge(totals, on=KEY, validate='many_to_one')
    c['others'] = c.system - c.own
    c['other_util'] = (c.util*c.all_gpus-c.own_util*c.gpus)/(c.all_gpus-c.gpus)
    c['other_coverage'] = 100*(c.ontime_h-c.timely)/(c.all_reference_h-c.reference_h)
    c['other_sales'] = c.trades-c.sales
    c['self_on'] = c.arm.str.startswith('rights_') if solo else c.stage.ne('control')
    c['rivals_on'] = c.arm.str.startswith('others_') if solo else c.stage.ne('control')
    c['source_stage'] = c.stage
    return c[PAIR + ['self_on','rivals_on','source_stage','arm','orders','reference_h','gpus','cpus'] + OUTCOMES]


def matrix(archive, solo):
    baseline = read_group(archive, False)
    off = baseline.loc[baseline.stage=='control']
    parts = [baseline.loc[baseline.stage!='control'], read_group(solo, True)]
    cells = pd.concat(parts + [off.assign(stage=s) for s in STEPS], ignore_index=True)
    if not np.isfinite(cells[OUTCOMES]).all().all():
        raise ValueError('Incomplete payoff or rate with zero denominator')
    fixed = cells.groupby(['window','seed','dc'])[['orders','reference_h','gpus','cpus']].agg(np.ptp)
    np.testing.assert_allclose(fixed, 0., atol=EPS)
    z = cells.set_index(PAIR + ['self_on','rivals_on'], verify_integrity=True).sort_index()
    changes = []
    profits = []
    for other in [False,True]:
        off, on = [z.xs((me,other), level=['self_on','rivals_on'])[OUTCOMES] for me in [False,True]]
        pd.testing.assert_index_equal(off.index, on.index)
        delta = on-off
        np.testing.assert_allclose(delta.own+delta.others, delta.system, atol=EPS)
        np.testing.assert_allclose(delta.sales+delta.other_sales, delta.trades, atol=EPS)
        changes.append(delta.assign(rivals_on=other))
        tag = 'on' if other else 'off'
        profits.append(pd.DataFrame({f'off_vs_{tag}':off.own, f'on_vs_{tag}':on.own,
                                     f'gain_{tag}':delta.own, f'other_{tag}':delta.others, f'system_{tag}':delta.system}))
    d = pd.concat(profits, axis=1)
    d['interaction'] = d.gain_on-d.gain_off
    d['min_gap'] = d[['gain_on','gain_off']].abs().min(axis=1)
    for k in THRESHOLDS:
        d[f'flip_{k}'] = (d.gain_off*d.gain_on < 0) & (d.min_gap > max(k,EPS))
    d['loss_to_on'] = d.gain_on.abs().where(d.flip_0, 0.)
    d['loss_to_off'] = d.gain_off.abs().where(d.flip_0, 0.)
    d['prefer_on_both'] = (d.gain_off>EPS) & (d.gain_on>EPS)
    d['prefer_off_both'] = (d.gain_off<-EPS) & (d.gain_on<-EPS)
    d['tie'] = d.min_gap<=EPS
    assert (d[['flip_0','prefer_on_both','prefer_off_both','tie']].sum(axis=1)==1).all()
    return z.reset_index(), pd.concat(changes).reset_index(), d.reset_index()


def scopes(x):
    yield '全部', x
    yield from x.groupby(x.window.str.split().str[0])
    yield from x.groupby('window')


def summarize(d, changes):
    flips, effects, intervals, stability = [], [], [], []
    for stage in STEPS:
        paired = d[d.stage.eq(stage)]
        for window, p in scopes(paired):
            for h in THRESHOLDS:
                flip = p[f'flip_{h}']
                flips.append(dict(stage=stage, window=window, pairs=len(p), threshold=h,
                    flipped=int(flip.sum()), pct=100*flip.mean(), to_on=int((flip & (p.gain_on>0)).sum()),
                    to_off=int((flip & (p.gain_on<0)).sum()),
                    loss_to_on=p.loc[flip,'loss_to_on'].mean(), loss_to_off=p.loc[flip,'loss_to_off'].mean(),
                    gain_off=p.gain_off.mean(), gain_on=p.gain_on.mean(), interaction=p.interaction.mean()))
        for (window, dc), p in paired.groupby(['window','dc']):
            a,b = ci(p.gain_off), ci(p.gain_on)
            stability.append(dict(stage=stage, window=window, dc=dc, gain_off=a['mean'], gain_on=b['mean'],
                off_lo=a['lo'], off_hi=a['hi'], on_lo=b['lo'], on_hi=b['hi'],
                flipped=int(p.flip_0.sum()), above5=int(p.flip_5.sum()),
                same_direction=bool(p.flip_0.all() and (p.gain_on>0).nunique()==1),
                separated=bool((a['lo']>EPS and b['hi']<-EPS) or (b['lo']>EPS and a['hi']<-EPS))))
        for rivals_on in [False, True]:
            x = changes[(changes.stage==stage) & (changes.rivals_on==rivals_on)]
            for window, z in scopes(x):
                key = dict(stage=stage, window=window, rivals_on=rivals_on, pairs=len(z))
                effects.append(dict(**key, **z[OUTCOMES].mean().to_dict(), own_abs=z.own.abs().mean(),
                    others_abs=z.others.abs().mean(), own_gain=int((z.own>EPS).sum()),
                    own_loss=int((z.own<-EPS).sum()), conflicts=int(((z.own*z.others<0)
                        & (z.own.abs()>1) & (z.others.abs()>1)).sum()),
                    own_changed=int((z.own.abs()>1).sum()), others_changed=int((z.others.abs()>1).sum()),
                    trade_changed=int(z.trades.ne(0).sum()), sales_changed=int(z.sales.ne(0).sum())))
                if window == '全部':
                    continue
                # DCs share homogeneous runs. Aggregate by seed before computing a t interval.
                means = z.groupby('seed')[OUTCOMES].mean()
                for field in OUTCOMES:
                    intervals.append(dict(**key, metric=field, **ci(means[field])))
    return [pd.DataFrame(a) for a in (flips,effects,intervals,stability)]


def workbook(path, d, changes, flips, effects, intervals, stability):
    from openpyxl import load_workbook
    names = dict(stage='经营动作', window='范围', dc='目标中心', seed='种子', rivals_on='其他三家', pairs='配对数',
        threshold='双侧门槛 AUD', flipped='反转数', pct='反转占比 %', to_on='关转开', to_off='开转关',
        loss_to_on='对手开启后损失', loss_to_off='对手关闭后损失', interaction='条件增益之差',
        gain_off='对手关时自己开启增益', gain_on='对手开时自己开启增益', other_off='对手关时三家利润变化',
        other_on='对手开时三家利润变化',system_off='对手关时总利润变化', system_on='对手开时总利润变化',
        off_vs_off='全关时自身利润', on_vs_off='仅自己开时自身利润', off_vs_on='仅自己关时自身利润',
        on_vs_on='全开时自身利润', min_gap='两侧最小差额', prefer_on_both='均偏好开', prefer_off_both='均偏好关',
        tie='至少一侧平局', own='自身利润', others='其余三家合计利润', system='系统总利润',
        own_coverage='自己覆盖率 pp', other_coverage='三家覆盖率 pp', coverage='系统覆盖率 pp',
        own_util='自己利用率 pp', other_util='三家利用率 pp', util='系统利用率 pp', sales='自己接单数',
        other_sales='三家接单数', trades='市场成交数', buy_n='自己外包数', bid_count='自己报价数',
        sell_h='自己接单卡时', sold='自己交易收入', bought='自己外包支出', fines='自己罚金', electricity='自己电费',
        own_abs='自身利润变动绝对值均值', others_abs='三家合计变动绝对值均值', own_gain='自己增收组数',
        own_loss='自己减收组数', conflicts='利益相反组数', own_changed='自身变化超 1 AUD',
        others_changed='三家合计变化超 1 AUD',trade_changed='成交数变化组数',sales_changed='接单数变化组数',
        metric='指标',mean='均差',sd='差值标准差',lo='95% 下界',hi='95% 上界',off_lo='对手关时下界',
        off_hi='对手关时上界',on_lo='对手开时下界',on_hi='对手开时上界',above5='双侧超 5 AUD 反转数',
        same_direction='五次同向反转', separated='两区间分居零两侧')
    names.update({f'flip_{k}':f'双侧超 {k} AUD 反转' for k in THRESHOLDS})
    def display(x):
        a = x.copy()
        a['stage'] = a.stage.map(STAGES)
        if 'rivals_on' in x:
            a['rivals_on'] = x.rivals_on.map({True:'全开',False:'全关'})
        if 'metric' in x:
            a['metric'] = x.metric.map(names)
        return a.rename(columns=names)
    notes = [
        ('如何理解开关','所有中心始终采用固定加价 25%。开表示启用该经营规则，关表示继续使用旧规则。两者都允许交易，关不等于退出市场。'),
        ('四种组合','每个窗口、种子、目标中心，回放全关、仅自己开、仅自己关、全开。此处比较整周启用规则的效果，未逐笔优化经营动作。'),
        ('单方影响','保持其余三家开关不变，只令目标中心从关改为开。利润为每周 AUD，其他三家利润为三家合计。正值表示增加，负值表示减少。'),
        ('经营动作','预留保护本地空闲卡，额度按 4 小时服务段控制预计外售卡时，排程每小时联合重排至多 6 笔本地待执行单。'),
        ('利益相反','自身利润与另外三家合计利润的变化方向相反，且双方绝对变化都大于 1 AUD。三家内部的盈亏可能相互抵消。'),
        ('动作反转','另外三家从全关改到全开时，自身开相对关的利润差异号，且两边绝对值严格超过同一门槛。零档排除差额不超过 0.0000001 AUD 的平局。'),
        ('损失','对手切换后仍沿用原先较优选择，相对新较优选择的利润差。汇总只统计达标反转组，无反转时显示 NA。逐对表平局或未反转记零。'),
        ('任务指标','覆盖率按签约订单的按时实际卡时除以全部参考卡时。利用率按占用卡时除以物理卡时。其余三家均按合计分子除以合计分母，差值单位为百分点。'),
        ('交易指标','接单数统计承接其他中心的合同，按签约计，不要求已付款。系统成交数是四中心接单数之和。接单卡时为原始参考工作量。'),
        ('统计范围','每周 4 家中心 × 5 个种子。两周按相同种子平均，再用 5 个种子的差值计算 t 区间。四窗口总计仅为描述性汇总。'),
        ('结论限制','对手行为会随轨迹响应。开关效果包含后续排程和交易连锁变化。共享轨迹的 80 组并非独立样本，事后反转无法直接证明在线可预测或均衡。')]
    top = 'stage window rivals_on pairs own others system own_abs others_abs own_changed others_changed conflicts sales trades coverage util'.split()
    sheets = {'说明':pd.DataFrame(notes, columns=['主题','含义']),
        '单方开关效果':display(effects[effects.window.isin(['全部','Kestrel','Alibaba'])][top]),
        '策略排序反转':display(flips[flips.window.eq('全部')].sort_values('threshold',kind='stable')),
        '各窗口效果':display(effects[effects.window.ne('全部')]),'各窗口反转':display(flips[flips.window.ne('全部')]),
        '反转案例':display(d[d.flip_0].sort_values('min_gap',ascending=False)),
        '逐对利润':display(d),'逐对指标变化':display(changes),'分种子稳定性':display(stability),
        '配对区间':display(intervals)}
    with pd.ExcelWriter(path,engine='xlsxwriter') as writer:
        b=writer.book
        head=b.add_format({'bg_color':'#163a55','font_color':'white','bold':True,'valign':'vcenter'})
        number=b.add_format({'num_format':'#,##0.0000;[Red]-#,##0.0000;0'})
        note=b.add_format({'text_wrap':True,'valign':'vcenter'})
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, startrow=1, index=False, header=False, na_rep='NA')
            sheet=writer.sheets[name]
            sheet.write_row(0,0,frame.columns.tolist(),head)
            sheet.set_row(0,27)
            sheet.freeze_panes(1,1 if name=='说明' else 3)
            if name=='说明':
                sheet.set_column(0,0,21)
                sheet.set_column(1,1,110,note)
                for i in range(len(frame)):
                    sheet.set_row(i+1,40)
            else:
                sheet.autofilter(0,0,len(frame),len(frame.columns)-1)
                for k,col in enumerate(frame):
                    sheet.set_column(k,k,max(17,2*len(col)+6,31 if col=='指标' else 0),number if frame[col].dtype.kind=='f' else None)
    wb=load_workbook(path,read_only=True)
    if [(s.title,s.max_row) for s in wb] != [(name,len(df)+1) for name,df in sheets.items()]:
        raise ValueError('Incomplete unilateral workbook')
    wb.close()


def main(archive, solo, out):
    cells, changes, pairs = matrix(archive, solo)
    flips, effects, intervals, stability = summarize(pairs, changes)
    tables = dict(payoffs=cells, changes=changes, paired=pairs, flips=flips, effects=effects,
                  intervals=intervals, seed_stability=stability)
    out.mkdir(parents=True, exist_ok=False)
    for k, v in tables.items():
        v.to_csv(out / (k+'.csv'), index=False)
    workbook(out / 'unilateral.xlsx', pairs, changes, flips, effects, intervals, stability)
    hashes = {str(p.resolve()): sha256(p.read_bytes()).hexdigest() for root in (archive,solo)
              for p in (root/'market_seeds.csv',root/'center_seeds.csv')}
    (out/'verified.json').write_text(json.dumps(dict(input_sha256=hashes,
        rows={k:len(v) for k,v in tables.items()},thresholds=THRESHOLDS),indent=2))
    print(flips[flips.window=='全部'].pivot(index='stage',columns='threshold',values='flipped').to_string())
    print(effects.loc[effects.window=='全部',['stage','rivals_on','own','others','system','sales','trades',
        'coverage','util','conflicts','own_changed','others_changed']].round(4).to_string(index=False))


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    for arg in ['archive','solo','out']:
        p.add_argument(arg,type=Path)
    a = p.parse_args()
    main(a.archive,a.solo,a.out)
