"""Matched weekly outcomes, with equal layout and window weights and paired FP differences."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from scipy.stats import t
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / 'half_pricing/results/full'
OLD = ('fp', 'park', 'ewa')
NEW = ('mahrl', 'dron', 'nfsp', 'decstream')
SCOPE = ['Kestrel', 'Alibaba', 'Kestrel W1', 'Kestrel W2', 'Alibaba W1', 'Alibaba W2']
PATH = ['window', 'seed', 'layout']
SEEDS = {101, 102, 103, 104, 105}
T95 = t.ppf(.975, len(SEEDS) - 1)
COMMON = ('profit gpu_util electricity fines transfer auction local_rev public_rev public_fine '
          'public_electricity public_margin public_n public_bids public_positive').split()
MARKET = COMMON + ('profit_total delivery_cost coverage ontime ontime_h trades service '
    'public_reg public_multi awarded public_on rejected above_budget no_registration '
    'public_multi_rate public_signed_rate public_reg_rate public_coverage '
    'jobs reference_h budget public_h public_budget public_bid_h ask multi peak dc_peak '
    'planned_overload measured_after_pct').split()
CENTER = COMMON + 'gpus cpus orders revenue local_n sold bought sell_n buy_n credit_in credit_out bid_count'.split()
LABELS = dict(fp='FP', park='Park', ewa='EWA', mahrl='MAHRL (Adapted)',
              dron='DRON-D3QN (Inspired)', nfsp='NFSP-D3QN (Inspired)', decstream='MAS-DecStream (Adapted)')


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def check(a, b, label):
    np.testing.assert_allclose(a, b, atol=1e-6, rtol=0, equal_nan=True, err_msg=label)


def verify(m, c, arm, plan):
    """All price, settlement and pairing checks precede aggregation."""
    for frame, axes in [(m, PATH), (c, PATH + ['dc'])]:
        require(not frame.duplicated(axes).any(), f'{arm} duplicate {axes}')
        require(set(frame.arm) == {arm}, f'{arm} incorrect arm name')
        for x in ('train_seed', 'training_seed', 'eval_seed'):
            if x in frame:
                require(frame[x].eq(frame.seed).all(), f'{arm} inconsistent {x}')
    m = m.set_index(PATH).sort_index()
    require(m.index.equals(plan.index), f'{arm} incomplete or extra layout, window or seed')
    c = c.set_index(PATH + ['dc']).sort_index()
    require(set(c.index.get_level_values('dc')) == {1,2,3,4}, f'{arm} expected DC1..DC4')
    for dc in (1,2,3,4):
        require(c.xs(dc, level='dc').index.equals(plan.index), f'{arm} incomplete DC{dc}')
    check(m.jobs, plan.test_orders, f'{arm} frozen orders')
    check(m.public_n, m.jobs // 2, 'public fraction')
    check(m.public_n, m.awarded + m.rejected, 'signed and rejected')
    require((m.awarded.le(m.public_reg) & m.public_multi.le(m.public_reg)
             & m.public_reg.le(m.public_n) & m.public_on.le(m.awarded)).all(), f'{arm} public funnel')
    check(m.budget, m.local_rev + m.public_rev + m.lost_unsigned + m.price_gap, 'budget')
    check(m.profit_total, m.profit*4, 'mean DC profit')
    check(m.profit_total, m.local_rev + m.public_rev - m.fines - m.electricity - m.transfer - m.auction, 'system ledger')
    check(m.coverage, 100*m.ontime_h/m.reference_h, 'coverage')
    check(m.delivery_cost, (m.electricity+m.transfer)/m.ontime_h.replace(0,np.nan), 'delivery cost')
    check(c.profit, c.revenue + c.sold - c.bought - c.fines - c.electricity - c.auction
          - c.transfer + c.credit_in - c.credit_out, 'DC ledger')
    check(c.public_margin, c.public_rev - c.public_fine - c.public_electricity, 'public contribution')
    check(c.orders, c.local_n + c.public_n, 'DC orders')
    sums = c.groupby(level=PATH).sum(numeric_only=True)
    for col in set(COMMON) - {'profit', 'gpu_util', 'public_n'}:
        check(sums[col], m[col], f'DC sum {col}')
    check(sums.public_n, m.awarded, 'public signed')
    check(sums.local_n, m.jobs-m.public_n, 'local jobs')
    check(sums.profit, m.profit_total, 'DC profits')
    check(sums.bought, sums.sold, 'payments')
    check(sums.credit_in, sums.credit_out, 'credits')
    check(sums.sell_n, m.trades, 'sales')
    check(sums.buy_n, m.trades, 'purchases')
    check((c.gpu_util*c.gpus).groupby(level=PATH).sum()/sums.gpus, m.gpu_util, 'GPU occupancy')
    m['public_multi_rate'] = 100*m.public_multi/m.public_n.replace(0,np.nan)
    m['public_reg_rate'] = 100*m.public_reg/m.public_n.replace(0,np.nan)
    m['public_signed_rate'] = 100*m.awarded/m.public_n.replace(0,np.nan)
    m['public_coverage'] = 100*m.public_ontime_h/m.public_h.replace(0,np.nan)
    for df, fields in [(m, MARKET), (c, CENTER)]:
        require(not np.isinf(df[fields].to_numpy()).any(), f'{arm} infinite observation')
        require(not df[fields].drop(columns=['delivery_cost','public_multi_rate','public_reg_rate',
                'public_signed_rate','public_coverage'], errors='ignore').isna().any().any(),
                f'{arm} missing observations')
    return m[MARKET+['arm']], c[CENTER+['arm']]


def crosscheck_paths(folder, arm, plan, raw):
    """Join fresh results to their exact seed, trained weights and order-level input check."""
    source = [[], []]
    trained = {}
    for p in plan.reset_index().itertuples(index=False):
        target = folder/'paths'/p.layout/f'{p.dataset}_{p.offset_h}'/str(p.seed)
        audit = json.loads((target/'verified.json').read_text())
        require(audit['verified'] and audit['paired_inputs'] and audit['phase']=='test', str(target))
        require((audit['window'], audit['layout'], audit['seed'], audit['arm'], audit['total_orders'])
                == (p.window,p.layout,p.seed,arm,p.test_orders), f'Wrong input identity {target}')
        if arm in ('mahrl','dron','nfsp'):
            pair = (p.dataset,p.seed)
            if pair not in trained:
                fit = folder/'fit'/p.dataset/str(p.seed)
                meta = json.loads((fit/'trained.json').read_text())
                require((meta['arm'],meta['dataset'],meta['seed'])==(arm,*pair), str(fit))
                require(set(meta['hashes'])=={f'dc{i}.pt' for i in range(1,5)}, str(fit))
                for file, digest in meta['hashes'].items():
                    require(sha256((fit/file).read_bytes()).hexdigest()==digest, f'Changed checkpoint {fit/file}')
                trained[pair]=meta['hashes']
            require(audit['trained']==trained[pair], f'Wrong trained seed {target}')
        blob = (target/'metrics.json').read_bytes()
        require(sha256(blob).hexdigest()==audit['hashes']['metrics.json'], f'Changed metrics {target}')
        m,centers=json.loads(blob)
        require(m['awarded']==audit['public_signed'] and m['public_n']==audit['public_count'], str(target))
        source[0].append(m)
        source[1].extend(centers)
    for actual,entries,keys in zip(raw,source,[PATH,PATH+['dc']]):
        expected=pd.DataFrame(entries).set_index(keys).sort_index()
        got=actual.set_index(keys).sort_index()
        pd.testing.assert_frame_equal(got[expected.columns],expected,check_dtype=False,rtol=0,atol=1e-7)


def read_all(root):
    plan = pd.read_csv(HERE/'evaluation_plan.csv').set_index(PATH).sort_index()
    require(len(plan)==75 and plan.index.is_unique and set(plan.index.get_level_values('seed'))==SEEDS
            and set(plan.index.get_level_values('window'))==set(SCOPE[2:]), 'Invalid paired evaluation plan')
    require(plan.groupby(level=['window','layout']).size().eq(5).all(), 'Missing seed in layout')
    prior = [pd.read_csv(REFERENCE/name) for name in ('market.csv','centers.csv')]
    market, centers, statuses = {}, {}, []
    for arm in OLD + NEW:
        folder = REFERENCE if arm in OLD else root/arm
        if arm in OLD:
            raw = [x.loc[x.arm.eq(arm)] for x in prior]
        elif not folder.exists():
            statuses.append((arm, '缺少结果目录，未纳入', 0))
            print('NOT RUN / ABSENT:', arm)
            continue
        else:
            raw = []
            for name in ('market.csv','centers.csv'):
                require((folder/name).is_file(), f'Incomplete results file {folder/name}')
                raw.append(pd.read_csv(folder/name))
            crosscheck_paths(folder,arm,plan,raw)
        m,c = verify(*raw,arm,plan)
        if arm != 'fp':
            for df,base,cols in [(m,market['fp'],'jobs public_n reference_h public_h budget public_budget local_rev'),
                                 (c,centers['fp'],'gpus cpus local_n local_rev')]:
                check(df[cols.split()],base[cols.split()],f'{arm} differs from matched FP inputs')
        market[arm],centers[arm] = m,c
        statuses.append((arm, '原方案，同配置整周' if arm in OLD else '新方案，完整配对', len(m)))
    return (pd.concat(list(market.values())).reset_index(),pd.concat(list(centers.values())).reset_index(),
            pd.DataFrame(statuses,columns=['arm','状态','轨迹数']))


def strict_mean(frame, groups, vals):
    """Every layout or week gets equal weight. An undefined component propagates to the average."""
    g=frame.groupby(groups,sort=False)[vals]
    return g.mean().where(g.count().eq(g.size(),axis=0)).reset_index()


def summaries(df, dc=False):
    keys = ['window','arm'] + (['dc'] if dc else [])
    metrics = CENTER if dc else MARKET
    weekly = strict_mean(df,keys+['seed'],metrics)
    pool = weekly.assign(window=weekly.window.str.split().str[0])
    require(pool.groupby(keys+['seed']).size().eq(2).all(), 'Missing week')
    seed = pd.concat([weekly,strict_mean(pool,keys+['seed'],metrics)],ignore_index=True)
    data=seed.melt(id_vars=keys+['seed'],value_vars=metrics,var_name='metric',value_name='value')
    join = [k for k in keys if k!='arm'] + ['seed','metric']
    ref=data.loc[data.arm=='fp',join+['value']].rename(columns={'value':'fp_value'})
    paired=data[data.arm!='fp'].merge(ref,on=join,validate='many_to_one',how='left')
    paired['value']=paired.value-paired.fp_value

    def intervals(observations):
        tab=observations.groupby(keys+['metric'],sort=False).value.agg(mean='mean',sd='std',n='count').reset_index()
        tab.loc[tab.n.ne(5),['mean','sd']]=np.nan
        half=T95*tab.sd/np.sqrt(5)
        return tab.assign(lo=tab['mean']-half,hi=tab['mean']+half)

    stats=intervals(data)
    long=stats.set_index(keys+['metric'])
    wide=pd.concat([long[s].unstack('metric').reindex(columns=metrics).add_suffix(
        '' if s=='mean' else '_'+s) for s in ('mean','sd','lo','hi')],axis=1)
    return wide.reset_index(), seed, intervals(paired)


ZH={'window':'窗口','arm':'方法','dc':'中心','metric':'指标','mean':'平均差','sd':'配对差标准差',
    'lo':'95% 下界','hi':'95% 上界','n':'有效种子','seed':'种子','profit':'中心利润 AUD',
    'gpu_util':'GPU 利用率 %','coverage':'按时工作量 %','delivery_cost':'按时成本 AUD/卡时',
    'public_multi_rate':'公共多家报价 %','public_signed_rate':'公共签约 %','trades':'本地委托笔数',
    'public_margin':'公共贡献 AUD','public_rev':'公共收入 AUD','local_rev':'本地收入 AUD',
    'fines':'罚金 AUD','electricity':'电费 AUD','sold':'代工收入 AUD','bought':'委托支出 AUD',
    'sell_n':'代工单量','buy_n':'发包单量','public_bids':'公共报价数','gpus':'GPU 数',
    'profit_total':'四中心利润 AUD','jobs':'到达笔数','public_reg_rate':'公共报名 %',
    'awarded':'公共签约数','public_coverage':'公共按时工作量 %','peak':'系统峰值 MW',
    'planned_overload':'计划越限 %','ontime':'按时订单 %'}
MARKET_VIEW='profit delivery_cost coverage gpu_util public_multi_rate public_signed_rate trades public_margin profit_total ontime electricity fines peak planned_overload'.split()
DC_VIEW='profit gpu_util public_margin public_rev local_rev public_n public_bids sold bought sell_n buy_n fines electricity gpus'.split()


def workbook(folder,tables,status):
    guides=[
        ('范围','每条轨迹为 168 h。Kestrel、Alibaba 分开汇总，W1 与 W2 各占一半。'),
        ('权重','同一周、方法和种子先等权平均全部均衡 GPU 布局，再对两周等权。比率按轨迹先算再平均。'),
        ('不确定性','样本标准差和双侧 t 区间来自五个配对种子。种子重复不能视为五个独立星期。'),
        ('配对','每个种子按同一数据、窗口和布局做方法减 FP。百分率的差值为百分点。缺失分母记为 NA。'),
        ('口径','单家利润为四中心平均，公共贡献为公共收入减公共罚金和归属电费。公共贡献只反映公共客户业务。'),
        ('竞争','公共多家报价率为至少两份有效报价的公共订单占全部公共订单比例。公共签约率分母也为全部公共订单。'),
        ('履约','按时工作量覆盖率分母包含所有到达任务。单位按时成本为电费及外部传输费之和除以按时交付参考卡时。'),
        ('权限','联合资源与定价、仅定价和委托参与属于不同决策权限。跨组差值是情景对照，不能仅归因于算法。'),
        ('核验','比对了固定输入汇总、全部种子布局、各中心账本与市场收支。逐单身份和环境状态由运行器核验。')]
    sheets={'口径':pd.DataFrame(guides,columns=['项目','说明']), '覆盖':status}
    for kind,view,title in [('market',MARKET_VIEW,'市场'),('center',DC_VIEW,'中心')]:
        keys=['window','arm']+(['dc'] if kind=='center' else [])
        summary=tables[kind+'_summary']
        ix=[c for name in view for c in [name,name+'_sd']]
        sheets[title+'均值与标准差']=summary[keys+ix]
        p=tables[kind+'_paired']
        sheets[title+'配对差']=p[p.metric.isin(view)].copy()
        sheets[title+'逐种子']=tables[kind+'_seeds'][keys+['seed']+view]
    names={**ZH, 'public_n':'公共签约数'}
    names.update({k+'_sd':v+' SD' for k,v in list(names.items())})
    dest=folder/'comparison.xlsx'
    with pd.ExcelWriter(dest,engine='openpyxl') as writer:
        for name,raw in sheets.items():
            frame=raw.copy()
            if 'arm' in frame:
                frame['arm']=frame.arm.map(LABELS)
            if 'metric' in frame:
                frame['metric']=frame.metric.replace(names)
            frame.rename(columns=names).to_excel(writer,sheet_name=name,index=False,na_rep='NA')
            ws=writer.sheets[name]
            ws.freeze_panes='B2' if name in ('口径','覆盖') else ('D2' if 'dc' in frame else 'C2')
            ws.auto_filter.ref=ws.dimensions
            ws.sheet_view.showGridLines=False
            ws.row_dimensions[1].height=34
            for cell in ws[1]:
                cell.fill=PatternFill('solid',fgColor='164B70')
                cell.font=Font(bold=True,color='FFFFFF',size=11)
                cell.alignment=Alignment(wrap_text=True,vertical='center')
            for j,col in enumerate(frame,1):
                width={'window':17,'arm':26,'metric':28,'dc':10,'状态':30,'说明':100}.get(col,19)
                ws.column_dimensions[get_column_letter(j)].width=width
            for i,row in enumerate(ws.iter_rows(min_row=2),2):
                if name=='口径':
                    ws.row_dimensions[i].height=38
                    row[1].alignment=Alignment(wrap_text=True,vertical='center')
                for j,cell in enumerate(row):
                    if i%2==0:
                        cell.fill=PatternFill('solid',fgColor='EAF3F8')
                    if isinstance(cell.value,float):
                        cell.number_format='#,##0.0000;[Red]-#,##0.0000;0.0000'
    wb=load_workbook(dest,read_only=True,data_only=True)
    try:
        for name,data in sheets.items():
            require(wb[name].max_row==len(data)+1 and wb[name].max_column==len(data.columns),name)
    finally:
        wb.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'results')
    root=p.parse_args().root.resolve()
    require(root.is_dir(),f'Missing results directory {root}')
    m,c,status=read_all(root)
    tables={'coverage_manifest':status}
    for name,df in [('market',m),('center',c)]:
        for ending,data in zip(('summary','seeds','paired'),summaries(df,name=='center')):
            tables[name+'_'+ending]=data
    out=root/'summary'
    with tempfile.TemporaryDirectory(dir=root) as staging:
        folder=Path(staging)
        for name,df in tables.items():
            df.to_csv(folder/(name+'.csv'),index=False,na_rep='NA')
        workbook(folder,tables,status)
        out.mkdir(exist_ok=True)
        for f in folder.iterdir():
            f.replace(out/f.name)
    print(f'PASS {len(m)} matched market and {len(c)} center rows. Included {list(m.arm.unique())}. Output {out}')


if __name__=='__main__':
    main()
