"""Offline tables for matched V5 seller trials. Never imported by a policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from ..analyze import W
from ..stages import ROOT

NEW = ('park', 'ewa', 'fp')
ALL = ('markup', 'cost', *NEW)
ARMS = ALL + tuple(f'{a}_dc{i}' for a in NEW for i in range(1, 5))
NAMES = dict(markup='固定加价 25%', cost='成本报价', park='Park', ewa='EWA', fp='FP')
FROZEN = ('job_id arrival owner est reserve contract actual due hard customer delay_penalty_rate '
          'termination_penalty input_data_size output_data_size transferable tier cpu gpu_count gpu_type samples_json').split()
BASE = ['window', 'seed']
CASH = 'revenue sold credit_in bought credit_out electricity fines transfer auction'.split()
SCORES = ['profit','delivery_cost','coverage','peak','planned_overload','gpu_util','ontime','trades','multi',
          'electricity','fines','unit_bid','unit_win','bid_count','pre_exceed','post_exceed','profit_total']


def pct(n, d):
    return 100*n/d if d else np.nan


def run_stats(folder, key, hours):
    audit = json.loads((folder/'verified.json').read_text())
    if not audit['verified']:
        raise ValueError(f'Unverified run {folder}')
    for file, digest in audit['hashes'].items():
        if sha256((folder/file).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Modified artifact {folder/file}')

    def read(k):
        fname = f'{k}.parquet'
        if fname not in audit['hashes']:
            raise ValueError(f'No checksum for {folder/fname}')
        return pd.read_parquet(folder/fname)

    full = read('jobs').sort_values('job_id').reset_index(drop=True)
    j = full.loc[full.arrival >= 0].set_index('job_id')
    a = read('orders').loc[lambda x: x.time >= 0].set_index('job_id').sort_index()
    if not j.index.is_unique or not a.index.equals(j.index) or not j.settled.notna().all():
        raise ValueError(f'Invalid order cohort in {folder}')
    b = read('bids').loc[lambda x: x.status.eq('valid') & x.job_id.isin(j.index)]
    g = read('grid').loc[lambda x: (x.q >= 0) & (x.q < hours*4)]
    c = read('centers').sort_values('dc').set_index('dc')
    np.testing.assert_array_equal(g.q.to_numpy(), np.arange(hours*4))
    np.testing.assert_array_equal(c.index, np.arange(4))
    owned = np.bincount(j.owner, minlength=4)
    if audit.get('allocation', 'equal') == 'equal' and np.ptp(owned) > 1:
        raise ValueError(f'Order assignment not balanced in {folder}')
    traded = j.outsourced
    on = j.status.eq('on_time')
    work = j.actual*j.gpu_count
    good = work[on].sum()
    multi = a.valid.ge(2)
    offered = a.valid.gt(0)
    if not (len(b) == a.valid.sum() and b.won.sum() == traded.sum() == audit['verified_trades']):
        raise ValueError(f'Bid reconciliation failed in {folder}')
    busy = g[[f'busy_h{i}' for i in range(1, 5)]].sum().to_numpy()
    expense = c.electricity.sum() + c.transfer.sum()
    np.testing.assert_allclose(c.profit.sum(), j.customer.sum()-j.fine.sum()-expense-j.auction.sum(), atol=1e-6)
    np.testing.assert_allclose([c.sold.sum(), c.bought.sum(), c.credit_in.sum(), c.credit_out.sum()],
                               [j.payment.sum(), j.payment.sum(), j.credit.sum(), j.credit.sum()], atol=1e-6)
    m = dict(**key, jobs=len(j), reference_h=work.sum(), ontime_h=good, ontime_n=on.sum(),
             late=j.status.eq('late').sum(), terminated=j.status.eq('terminated').sum(), unstarted=j.start.isna().sum(),
             profit=c.profit.mean(), profit_total=c.profit.sum(), delivery_cost=expense/good if good else np.nan,
             coverage=pct(good, work.sum()), ontime=pct(on.sum(), len(j)), sla=pct((~on).sum(), len(j)),
             gpu_util=pct(busy.sum(), hours*c.gpus.sum()), transfer=c.transfer.sum(), fines=c.fines.sum(),
             electricity=c.electricity.sum(), auction=c.auction.sum(), service=c.sold.sum(), credit=c.credit_out.sum(),
             ask=a.ask.sum(), participants=a.registered.gt(0).sum(), offered=offered.sum(), bid_count=len(b),
             multi=multi.sum(), multi_of_all=pct(multi.sum(), len(j)), multi_of_offered=pct(multi.sum(), offered.sum()),
             trades=traded.sum(), timely_trades=(traded & on).sum(), trade_per_ask=pct(traded.sum(), a.ask.sum()),
             traded_h=work[traded].sum(), unit_bid=b.unit_price.mean(), unit_win=j.unit_price[traded].mean(),
             peak=(g.base_mw+g.dc_mw).max(), dc_peak=g.dc_mw.max(), energy=g.dc_mw.sum()*.25,
             backup_mwh=g.backup_mw.sum()*.25, max_line=g.max_line_pct.max(),
             pre_exceed=100*g.pre_max_line_pct.gt(100.000001).mean(),
             post_exceed=100*g.max_line_pct.gt(100.000001).mean(), planned_overload=np.nan)
    sites = []
    for i, row in c.iterrows():
        home = j.owner.eq(i)
        sale = traded & j.executor.eq(i)
        buy = traded & home
        offers = b.loc[b.bidder.eq(i)]
        sites.append(dict(**key, dc=i+1, **row.to_dict(), orders=home.sum(), reference_h=work[home].sum(),
                          coverage=pct(work[home & on].sum(), work[home].sum()), ontime=pct((home & on).sum(), home.sum()),
                          gpu_util=pct(busy[i], hours*row.gpus), buy_n=buy.sum(), sell_n=sale.sum(),
                          buy_h=work[buy].sum(), sell_h=work[sale].sum(), bid_count=len(offers),
                          unit_bid=offers.unit_price.mean(), unit_win=j.unit_price[sale].mean(),
                          win_pct=pct(sale.sum(), len(offers)), paid_n=(sale & j.payment.gt(0)).sum()))
    return m, sites, full[FROZEN]


def one_seed(args):
    root, dataset, off, seed, hours = args
    rows, sites, frozen = [], [], None
    for arm in ARMS:
        folder = root/f'{dataset}_{off}'/str(seed)/arm
        key = dict(window=W[off], seed=seed, arm=arm)
        m, s, cohort = run_stats(folder, key, hours)
        if frozen is None:
            frozen = cohort
        else:
            pd.testing.assert_frame_equal(cohort, frozen, check_exact=True)
        rows.append(m)
        sites.extend(s)
    return rows, sites


def summarize(df, keys, fields, ci=False):
    """Always pair within seed first. Undefined ratios use their actual number of pairs."""
    g = df.groupby(keys, sort=False)
    if not (g.seed.nunique().eq(5).all() and g.size().eq(5).all()):
        raise ValueError(f'Expected five paired runs for {keys}')
    mu, sd, n = g[fields].mean(), g[fields].std(), g[fields].count()
    frames = [mu, sd.add_suffix('_sd'), n.add_suffix('_nobs')]
    if ci:
        err = sd * t.ppf(.975, n.to_numpy()-1)/np.sqrt(n.where(n > 1))
        frames.extend([(mu-err).add_suffix('_lo'), (mu+err).add_suffix('_hi')])
    return pd.concat(frames, axis=1).reset_index()


def attach_plan(m, runs):
    plan=pd.read_csv(runs.parent/('plan_'+runs.name)/'seeds.csv')
    if len(m)!=len(plan) or not plan.rechecked_tables.eq(8).all():
        raise ValueError("Missing independent planning replays")
    out=m.drop(columns=['planned_overload']).merge(plan,on=['window','seed','arm'],how='left',validate='1:1')
    if out.planned_pct.isna().any():
        raise ValueError("Missing advance plan")
    return out.drop(columns=['rechecked_tables']).rename(columns={'planned_pct':'planned_overload'})


def tables(m, s):
    same = m.loc[m.arm.isin(ALL)]
    center = s.loc[s.arm.isin(ALL)]
    ref = same.loc[same.arm.eq('markup')].set_index(BASE)
    comp = same.loc[same.arm.ne('markup')].copy()
    comp[SCORES] = comp[SCORES].values - ref.loc[pd.MultiIndex.from_frame(comp[BASE]), SCORES].values
    delta = comp[BASE+['arm']+SCORES]
    cash_cols = ['profit', *CASH, 'buy_n', 'sell_n', 'coverage', 'gpu_util', 'bid_count', 'win_pct', 'unit_bid']
    own = s.loc[~s.arm.isin(ALL) & s.arm.str.endswith(tuple(f'_dc{i}' for i in range(1,5)))].copy()
    own = own.loc[own.arm.str[-1].astype(int).eq(own.dc)].copy()
    own['method'] = own.arm.str.split('_').str[0]
    index = BASE+['dc']
    site_ref = center.loc[center.arm.eq('markup')].set_index(index)
    baseline = site_ref.loc[pd.MultiIndex.from_frame(own[index])].reset_index(drop=True)
    u = own[BASE+['dc','method','profit','bid_count','sell_n','win_pct']].reset_index(drop=True)
    u['base_profit'] = baseline.profit
    for key in cash_cols:
        u['d_'+key] = own[key].to_numpy() - baseline[key]
    u['d_total'] = (m.set_index(BASE+['arm']).loc[pd.MultiIndex.from_frame(own[BASE+['arm']])].profit_total.to_numpy()
                    - ref.loc[pd.MultiIndex.from_frame(own[BASE])].profit_total.to_numpy())
    u['d_others'] = u.d_total-u.d_profit
    u['gain'] = (u.d_profit > 1e-7).astype(int)
    np.testing.assert_allclose(u.d_profit, u.d_revenue + u.d_sold + u.d_credit_in - u.d_bought -
                               u.d_credit_out - u.d_electricity - u.d_fines - u.d_transfer - u.d_auction, atol=1e-6)
    vals = [k for k in u.columns if k not in BASE+['method','dc']]
    groups = u.groupby(BASE+['method'], sort=False)
    if not (groups.dc.nunique().eq(4).all() and groups.size().eq(4).all()):
        raise ValueError('Missing unilateral runs')
    rotated = groups[vals].mean().reset_index()
    frames = {
        'market': summarize(same, ['window','arm'], list(same.columns[3:])),
        'center': summarize(center, ['window','arm','dc'], list(center.columns[4:])),
        'paired': summarize(delta, ['window','arm'], SCORES, True),
        'unilateral': summarize(u, ['window','method','dc'], vals, True),
        'rotation': summarize(rotated, ['window','method'], vals, True),
        'market_seeds': m, 'center_seeds': s, 'paired_seeds': delta,
        'unilateral_seeds': u, 'rotation_seeds': rotated,
    }
    # For the dataset-level comparison average paired weekly metrics within a seed.
    # Never pretend that 2 weeks x 5 assignments are 10 independent observations.
    for key, frame, who, cols, ci in [('datasets', same, 'arm', SCORES, False),
                                     ('datasets_paired', delta, 'arm', SCORES, True),
                                     ('datasets_rotation', rotated, 'method', vals, True)]:
        grouped = frame.assign(dataset=frame.window.str.split().str[0]).groupby(['dataset',who,'seed'], sort=False)
        if not grouped.window.nunique().eq(2).all():
            raise ValueError('Each dataset must have both windows')
        weekly = grouped[cols].mean().where(grouped[cols].count().eq(2))
        frames[key] = summarize(weekly.reset_index(), ['dataset',who], cols, ci)
    return frames


NOTES = [
    ('实验', 'D 组订单按数量均分。Kestrel H100 和 Alibaba Spot A100 各两周，种子 101–105。'),
    ('样本', '每周正式到达 168 小时，预热 24 小时，清尾 192 小时。订单按到达时刻归属，预热单不计客户合同或成交。'),
    ('同策', '四家都使用指定报价方法。每家利润为同次运行四家经营利润的平均数。'),
    ('轮换', '每次仅换一家卖方，另外三家保留 25% 加价并自由响应。每个种子先平均四次目标站差值，再统计五个种子。'),
    ('差值', '实验方法减固定加价 25%。每个种子匹配同一窗口和归属。正的成本变化表示开支增加。'),
    ('不确定性', '均值 ± 样本标准差。配对区间为双侧 95% t 区间，未校正多重比较。仅反映给定窗口的种子变化。'),
    ('两周汇总', '同一数据集两个窗口等权，先在种子内取平均。各项均为周指标的均值，不能解释为两周合计、合并比率或两周最高峰。'),
    ('经营利润', 'AUD。客户合同收入 + 卖单收入 + 双边赔付收入 − 采购、赔付支出、电费、罚金、传输和询价费。沿用 V5 终止单客户收入规则。'),
    ('单位成本', '正式期和清尾电费及外部传输费之和 ÷ 按时交付的参考 GPU·h，单位 AUD/GPU·h。'),
    ('按时覆盖', '按时交付参考卡时占全部正式到达参考卡时的百分比。参考卡时为原始实际时长乘申请 GPU 数，含未启动和终止单。'),
    ('按时单率', '按时单数 ÷ 全部正式到达单数。中心覆盖和按时单率按原签约中心统计。'),
    ('利用率', '正式周电表记录的占用 GPU·h ÷ GPU 数 ÷ 168 小时。含从预热跨入的在运负荷，不含清尾。'),
    ('交易', '签约即统计一笔，可能最终不获付款。成交价取签约单价的算术均值。卖方中标率按有效报价次数作分母。'),
    ('峰值', '正式周 672 个 15 分钟时段中，外部基础负荷与四家实际负荷之和的最大值，单位 MW。'),
    ('计划越限', '滚动口径。每个 15 分钟期初读取四站预约，按同期背景负荷计算备用出力前超限线路时段数 ÷ (37 × 672)。'),
    ('供电压力', '按实测负荷校核。调度前后各自统计至少一条线路负载率超过 100.000001% 的时段占比，仅作物理诊断。'),
    ('取值', '主表基于四家同策路径，中心编号从 1 开始。原始 Parquet 编号从 0 开始。分母为零记 NA。')
]


def compact(frame, fields, headers):
    d = frame[fields.split()].copy()
    d.columns = headers.split()
    return d.replace(NAMES)


def workbook(f, out):
    first = 'arm profit profit_sd delivery_cost delivery_cost_sd coverage coverage_sd peak peak_sd planned_overload planned_overload_sd gpu_util gpu_util_sd ontime ontime_sd trades trades_sd'
    labels = '策略 每家利润 利润SD 单位成本 成本SD 按时覆盖% 覆盖SD 峰值MW 峰值SD 计划越限% 越限SD 利用率% 利用SD 按时单率% 单率SD 成交数 成交SD'
    sheets = {
        '口径': pd.DataFrame(NOTES, columns=['项目','定义']),
        '数据集周均': compact(f['datasets'],'dataset '+first,'数据集 '+labels),
        '逐周主表': compact(f['market'],'window '+first,'窗口 '+labels),
        '四家同策配对': compact(f['paired'],
            'window arm profit profit_lo profit_hi coverage coverage_lo coverage_hi gpu_util gpu_util_lo gpu_util_hi trades trades_lo trades_hi',
            '窗口 策略 每家利润差 利润下界 利润上界 覆盖差pp 覆盖下界 覆盖上界 利用率差pp 利用下界 利用上界 成交差 成交下界 成交上界'),
        '市场与履约': compact(f['market'],
            'window arm jobs reference_h ontime_n late terminated unstarted ask participants offered multi multi_of_all multi_of_offered trades timely_trades trade_per_ask unit_bid unit_win',
            '窗口 策略 到达单 参考卡时 按时单 迟交 终止 未启动 询价 有报名 有效报价单 多方报价单 占全部% 占有报价单% 成交 按时成交单 成交占询价% 均报价 均成交价'),
        '电网': compact(f['market'],
            'window arm peak dc_peak energy electricity backup_mwh planned_overload pre_exceed post_exceed max_line',
            '窗口 策略 系统峰值MW 算力峰值MW 周用电MWh 含清尾电费 备用电MWh 计划越限% 调度前超限时段% 调度后超限时段% 最高线路负载%'),
        '中心账本': compact(f['center'],
            'window arm dc profit profit_sd orders gpus gpu_util coverage ontime buy_n sell_n bid_count win_pct unit_win revenue sold bought credit_in credit_out electricity fines transfer auction',
            '窗口 策略 中心 利润 利润SD 签约单 GPU 利用率% 覆盖% 按时单率% 发包数 承接数 有效报价数 条件中标率% 成交均价 客户收入 卖单收入 采购 收赔款 付赔款 电费 罚金 传输费 询价费'),
        '单中心替换': compact(f['unilateral'],
            'window method dc base_profit profit d_profit d_profit_sd d_profit_lo d_profit_hi gain d_others d_total bid_count sell_n win_pct',
            '窗口 新策略 目标中心 原利润 新利润 自身差值 差值SD 下界 上界 正差种子比例 其他三家合计差 四家合计差 有效报价 承接数 条件中标率%'),
        '单中心盈亏分解': compact(f['unilateral'],
            'window method dc d_profit d_revenue d_sold d_credit_in d_bought d_credit_out d_electricity d_fines d_transfer d_auction',
            '窗口 新策略 目标中心 自身差值 客户收入差 卖单收入差 收赔款差 采购差 付赔款差 电费差 罚金差 传输费差 询价费差'),
        '轮换均值': compact(f['rotation'],
            'window method base_profit profit d_profit d_profit_sd d_profit_lo d_profit_hi d_others d_total d_sell_n d_electricity d_fines',
            '窗口 新策略 原利润 新利润 自身差值 差值SD 下界 上界 其他三家合计差 四家合计差 承接数差 电费差 罚金差'),
        '逐种子市场': f['market_seeds'], '逐种子账本': f['center_seeds'],
        '逐种子配对': f['paired_seeds'], '逐种子替换': f['unilateral_seeds'],
    }
    path=out/'recent.xlsx'
    with pd.ExcelWriter(path, engine='xlsxwriter') as writer:
        head = writer.book.add_format(dict(bold=True, bg_color='#164253', font_color='white', align='center', valign='vcenter'))
        numeric = writer.book.add_format({'num_format':'#,##0.0000;[Red]-#,##0.0000;0.0000'})
        precise = writer.book.add_format({'num_format':'0.000000;[Red]-0.000000;0.000000'})
        note = writer.book.add_format({'valign':'vcenter','text_wrap':True})
        for label, df in sheets.items():
            df.to_excel(writer, sheet_name=label, index=False, na_rep='NA')
            ws=writer.sheets[label]
            ws.hide_gridlines(2)
            ws.freeze_panes(1,1 if label=='口径' else 2)
            if label!='口径':
                ws.autofilter(0,0,len(df),len(df.columns)-1)
            for j, col in enumerate(df.columns):
                fmt = precise if any(x in col for x in ('单价','均价','均报价','均成交价','峰值','unit_','peak')) else numeric
                ws.set_column(j,j,max(16,len(col)*2+3),fmt if df[col].dtype.kind=='f' else None)
                ws.write(0,j,col,head)
            if label=='口径':
                ws.set_column(1,1,114,note)
                for i in range(1,len(df)+1):
                    ws.set_row(i,32)
            ws.set_row(0,27)
    from openpyxl import load_workbook
    book=load_workbook(path,read_only=True)
    for name,df in sheets.items():
        if book[name].max_row != len(df)+1:
            raise ValueError(f'Incomplete worksheet {name}')
    book.close()


def signed(v):
    """Avoid turning small but measurable differences into negative zero."""
    return f'{v:+.4f}' if 0 < abs(v) < .005 else f'{v:+.2f}'


def figures(f, out):
    import matplotlib.pyplot as plt
    from matplotlib import font_manager, colors
    for weight in (400,700):
        font=ROOT.parent/f'shared_grid/fonts/noto{weight}.ttf'
        font_manager.fontManager.addfont(str(font))
    fg, muted = '#193744', '#506977'
    bg = '#f6f9fb'
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),
                         'axes.unicode_minus':False, 'font.size':11, 'text.color':fg,
                         'axes.labelcolor':fg,'xtick.color':muted,'ytick.color':fg,'axes.titlecolor':fg})
    (out/'figures').mkdir()
    for market in (True,False):
        fig,axes=plt.subplots(2,2,figsize=(13.5,7.6),facecolor=bg)
        fig.subplots_adjust(left=.095,right=.96,bottom=.105,top=.795,wspace=.33,hspace=.56)
        if market:
            title='四家同时换报价策略，每家平均利润变化多少？'
            sub='相对固定加价 25% 的周均差值  |  AUD / 家     ● 均值，横线为五个配对种子的 95% 置信区间'
        else:
            title='只有一家改变报价策略，它自己多赚或少赚多少？'
            sub='每格单独重跑。其余三家沿用固定加价 25% 并独立响应。数字为目标中心的周利润差值，单位 AUD。'
        fig.text(.047,.919,title,fontsize=20,weight='bold')
        fig.text(.047,.861,sub,fontsize=11.5,color=muted)
        for window,ax in zip(W.values(),axes.flat):
            ax.set_title(window,loc='left',fontsize=14,weight='bold',pad=9)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0,pad=5)
            if market:
                df=f['paired'].loc[lambda d:d.window.eq(window)].set_index('arm').loc[list(ALL[1:])]
                mx=max(abs(df.profit_lo).max(),abs(df.profit_hi).max(),.01)
                ax.set_xlim(-1.1*mx,1.1*mx)
                ax.set_ylim(3.6,-.6)
                ax.axvline(0,color='#879cab',lw=1)
                ax.grid(axis='x',color='#e6ebef',lw=.8)
                ax.set_yticks(range(4),[NAMES[a] for a in df.index])
                ax.tick_params(axis='x',labelsize=9)
                ax.locator_params(axis='x',nbins=5)
                for y,row in enumerate(df.itertuples()):
                    val=row.profit
                    color = '#087969' if val>=0 else '#bd531e'
                    ax.errorbar(val, y, xerr=max(0,row.profit_hi-val), color=color, capsize=4, fmt='o',lw=1.7)
                    ax.text(1.025,y,signed(val),va='center',ha='left',color=color,fontsize=10,
                            transform=ax.get_yaxis_transform(),weight='bold')
            else:
                a=f['unilateral'].loc[lambda d:d.window.eq(window)].pivot(index='method',columns='dc',values='d_profit').loc[list(NEW)].values
                mx=max(abs(a).max(),.01)
                cmap=colors.LinearSegmentedColormap.from_list('delta',['#ac4619','#fbfbfa','#027062'])
                ax.imshow(a,cmap=cmap,aspect='auto',vmin=-mx,vmax=mx)
                ax.set_yticks(range(3),[NAMES[m] for m in NEW])
                ax.set_xticks(range(4),[f'DC{i}' for i in range(1,5)])
                for (i,j), val in np.ndenumerate(a):
                    ax.text(j,i,signed(val),ha='center',va='center',weight='bold',color='white' if abs(val)>.70*mx else fg)
        fig.text(.047,.035,'各面板独立缩放。绿色表示增加，橙色表示减少。周间差异和随机分单的不确定性应分别解读。',color=muted,fontsize=10)
        fig.savefig(out/f'figures/{"market" if market else "individual"}.png',dpi=165,bbox_inches='tight')
        plt.close(fig)


def pm(row, name, digits):
    value = getattr(row,name)
    return 'NA' if not np.isfinite(value) else f'{value:.{digits}f} ± {getattr(row,name+"_sd"):.{digits}f}'


def interval(row, name):
    value = getattr(row,name)
    if not np.isfinite(value):
        return 'NA'
    return f'{signed(value)} [{signed(getattr(row,name+"_lo"))}, {signed(getattr(row,name+"_hi"))}]'


def markdown(f, out):
    lines=['# Arena V5 卖方报价实验数据表', '',
           '[Excel 工作簿](recent.xlsx) · [逐次市场](market_seeds.csv) · [逐中心账本](center_seeds.csv) · [单站配对](unilateral_seeds.csv)', '',
           '主实验包含 340 次回放。每个窗口 5 个配对种子，每个种子 5 个四家同策配置和 12 个单中心替换配置。Park、EWA 与 FP 均只迁移卖方报价决策。', '',
           '## 四家同时采用同一报价方法', '',
           '两周等权，先按种子取周均，再给出五个种子均值 ± 样本标准差。利润单位为 AUD / 家 / 周，成本单位为 AUD / 按时 GPU·h。', '',
           '| 数据集 | 方法 | 经营利润 ↑ | 单位成本 ↓ | 按时工作量覆盖率 % ↑ | 系统峰值 MW ↓ | 计划线路越限率 % ↓ | GPU 利用率 % ↑ | 按时订单率 % ↑ |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for x in f['datasets'].itertuples():
        lines.append(f'| {x.dataset} | {NAMES[x.arm]} | {pm(x,"profit",2)} | {pm(x,"delivery_cost",4)} | {pm(x,"coverage",2)} | {pm(x,"peak",5)} | {pm(x,"planned_overload",3)} | {pm(x,"gpu_util",2)} | {pm(x,"ontime",2)} |')
    lines += ['', '计划越限率来自额外的 15 分钟期初预约快照，反映实时滚动计划，不能当成日前计划。实测与备用电源出力后的结果另列。', '',
              '![配对差与区间](figures/market.png)', '', '## 各周表现', '',
              '变化列为相对固定加价 25% 的配对差和 95% 区间。多方报价要求同一单至少两份有效报价。成交单价为 AUD/GPU·h。', '',
              '| 窗口 | 方法 | 每家利润 | 利润变化 | 按时覆盖 % | 利用率 % | 询价 | 多方报价 | 成交 | 成交单价 |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    pair=f['paired'].set_index(['window','arm'])
    for x in f['market'].itertuples():
        diff = '参照' if x.arm=='markup' else interval(pair.loc[x.window,x.arm], 'profit')
        lines.append(f'| {x.window} | {NAMES[x.arm]} | {pm(x,"profit",2)} | {diff} | {x.coverage:.2f} | {x.gpu_util:.2f} | {x.ask:.1f} | {x.multi:.1f} | {x.trades:.1f} | {pm(x,"unit_win",4)} |')
    lines += ['', '## 每次只替换一家卖方', '',
              '固定其他三家的加价策略，分别轮换 DC1–DC4。每个种子先对四个目标站的结果取均值。每轮其他中心仍能独立改变成交与排程。', '',
              '![各中心策略变化](figures/individual.png)', '',
              '| 窗口 | 新策略 | 目标站利润变化 [95% 区间] | 其他三家合计变化 | 四家合计变化 | 目标站承接数变化 | 电费变化 | 罚金变化 |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for x in f['rotation'].itertuples():
        lines.append(f'| {x.window} | {NAMES[x.method]} | {interval(x,"d_profit")} | {signed(x.d_others)} | {signed(x.d_total)} | {signed(x.d_sell_n)} | {signed(x.d_electricity)} | {signed(x.d_fines)} |')
    lines += ['', '## 数据口径', ''] + [f'- **{name}**　{note}' for name,note in NOTES]
    lines += ['', '## 文件索引', '',
              '同名 CSV 保留未舍入数据。各表以 window、seed、arm 或 method、dc 识别窗口、随机种子、方法和中心。', '',
              '| 文件 | 内容 |', '|---|---|',
              '| market / center | 四家同策的逐周市场与逐中心结果 |',
              '| market_seeds / center_seeds | 全部 340 条市场和 1,360 条中心账本，含单站实验 |',
              '| paired / paired_seeds | 四家同策相对固定加价的周差值及逐种子记录 |',
              '| unilateral / unilateral_seeds | 各中心单独替换相对于固定加价的盈亏分解 |',
              '| rotation / rotation_seeds | 单中心替换的四次轮换均值 |',
              '| datasets / datasets_paired / datasets_rotation | 两周等权的同策结果、同策差值与轮换差值 |', '',
              '后缀 `_sd` 为样本标准差，`_lo`、`_hi` 为区间端点，`_nobs` 为有效种子数。单站表 `d_` 字段为替换后减替换前，费用列保留原本的借方符号。']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n', encoding='utf8')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('runs', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--workers',type=int,default=5)
    args=parser.parse_args()
    settings=json.loads((args.runs/'configs.json').read_text())
    c=settings['markup']
    required = dict(hours=168, tail=192, warm=24, seeds=[101,102,103,104,105],
                    windows={'kestrel':[288,552], 'alibaba':[1320,2160]}, allocation='equal')
    for arm in ARMS:
        if any(settings[arm].get(k) != v for k,v in required.items()):
            raise ValueError(f'Not the main experiment for {arm}')
    tasks=[(args.runs,d,o,s,c['hours']) for d,offs in c['windows'].items() for o in offs for s in c['seeds']]
    args.out.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(args.workers) as pool:
        result=list(pool.map(one_seed,tasks))
    m, s = [pd.DataFrame([row for pair in result for row in pair[k]]) for k in range(2)]
    frames=tables(attach_plan(m,args.runs),s)
    for key,frame in frames.items():
        frame.to_csv(args.out/f'{key}.csv',index=False,na_rep='NA')
    figures(frames,args.out)
    workbook(frames,args.out)
    markdown(frames,args.out)
    print('Verified',len(frames['market_seeds']),'runs and',len(frames['center_seeds']),'site ledgers.')
    print(frames['datasets'][['dataset','arm','profit','coverage','gpu_util','trades']].round(3).to_string(index=False))
    print(frames['datasets_rotation'][['dataset','method','d_profit','d_profit_lo','d_profit_hi']].round(3).to_string(index=False))

if __name__=='__main__':
    main()
