"""Compare five paired 50/50 market variants. Run after all simulation outputs close."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from openpyxl import load_workbook

ARCHIVE = Path(__file__).resolve().parents[1] / 'half_market' / 'results'
STAGES = ['old','settle','informed','split','full']
TITLE = dict(old='0 原 50/50', settle='1 按成交额计罚', informed='2 披露并计入风险',
             split='3 分市场历史与学习', full='4 独立公共报价')
HOM = ['park','ewa','fp']
ROLES = HOM + [f'{x}_dc{i}' for x in ['park','fp'] for i in range(1,5)]
KEY = ['window','seed','layout','arm']
T95 = t.ppf(.975,4)
WEEKS = ['Kestrel W1','Kestrel W2','Alibaba W1','Alibaba W2']
DATASETS = ['Kestrel','Alibaba']
AMOUNTS = ['local_rev','public_rev','public_fine','public_electricity','public_margin','fines','electricity','auction','transfer']
PAIR = list(zip(STAGES[:-1],STAGES[1:]))+[('old','full')]

def ratio(x,y):
    return x / y.replace(0,np.nan)

def verify_paths(folder,stage):
    m = pd.read_csv(folder/'market.csv')
    c = pd.read_csv(folder/'centers.csv')
    arms = ROLES if stage in ['old','full'] else HOM
    if set(m.arm)!=set(arms) or len(m)!=75*len(arms) or len(c)!=4*len(m):
        raise ValueError(f'{folder} incomplete or unexpected profiles')
    assert not m.duplicated(KEY).any() and not c.duplicated(KEY+['dc']).any()
    assert set(c.dc)=={1,2,3,4} and set(m.seed)==set(range(101,106))
    assert set(m.window)==set(WEEKS)
    assert m.groupby(['window','seed','layout']).size().eq(len(arms)).all()
    assert m.groupby(['window','seed']).layout.nunique().unstack().loc[WEEKS].eq([4,6,4,1],axis=0).all().all()
    assert (m.public_n==m.jobs//2).all() and (m.awarded+m.rejected==m.public_n).all()
    assert (m.public_ties<=m.awarded).all() and (m.public_on<=m.awarded).all()
    assert (m.measured_after_pct==0).all()
    def check(x,y):
        np.testing.assert_allclose(x,y,rtol=0,atol=1e-6)
    check(m.budget,m.local_rev+m.public_rev+m.lost_unsigned+m.price_gap)
    check(m.public_margin,m.public_rev-m.public_fine-m.public_electricity)
    check(m.profit_total,m.local_rev+m.public_rev-m.fines-m.electricity-m.transfer-m.auction)
    check(m.profit_total,m.profit*4)
    check(c.profit,c.revenue+c.sold-c.bought-c.fines-c.electricity-c.auction-c.transfer+c.credit_in-c.credit_out)
    check(c.public_margin,c.public_rev-c.public_fine-c.public_electricity)
    s = c.groupby(KEY).sum(numeric_only=True)
    r = m.set_index(KEY).loc[s.index]
    check(s.public_n,r.awarded)
    check(s.local_n,r.jobs-r.public_n)
    check(s.profit,r.profit_total)
    check(s.bought,s.sold)
    check(s.credit_in,s.credit_out)
    check(s[AMOUNTS],r[AMOUNTS])
    return m.assign(stage=stage),c.assign(stage=stage)

def aligned(root):
    market=[]; centers=[]
    for stage in STAGES:
        m,c=verify_paths(ARCHIVE if stage=='old' else root/stage,stage)
        market.append(m);centers.append(c)
    m=pd.concat(market,ignore_index=True)
    c=pd.concat(centers,ignore_index=True)
    for d,keys,fields in [(m,KEY[:-1],['jobs','public_n','reference_h','public_h','budget','public_budget','local_rev']),
                          (c,KEY[:-1]+['dc'],['gpus','cpus','local_n','local_rev'])]:
        g=d.groupby(keys)[fields]
        assert (g.max()-g.min()).abs().max().max()<1e-7
    return m,c

def by_seed(d,groups):
    # Each window contributes one observation per seed, independent of the number of GPU layouts.
    z=d.drop(columns='layout').groupby(['window',*groups,'seed'],as_index=False).mean(numeric_only=True)
    pool=z.assign(window=z.window.str.split().str[0]).groupby(['window',*groups,'seed'])
    assert pool.size().eq(2).all()
    return pd.concat([z,pool.mean(numeric_only=True).reset_index()],ignore_index=True)

def derive(df):
    # Monetary shares and prices use counts or billable hours as weights.
    return df.assign(
        public_pct_receipts=100*ratio(df.public_rev,df.local_rev+df.public_rev),
        tied_pct=100*ratio(df.public_ties,df.awarded),
        positive_pct=100*ratio(df.public_positive,df.awarded),
        margin_per_award=ratio(df.public_margin,df.awarded),
        unit_award=ratio(df.public_rev,df.public_bid_h),
        budget_unit_signed=ratio(df.public_rev+df.price_gap,df.public_bid_h),
        break_even_unit=ratio(df.public_fine+df.public_electricity,df.public_bid_h),
        public_pre_fine=df.public_rev-df.public_electricity,
        fine_pct=100*ratio(df.public_fine,df.public_rev))

def estimates(seeds,dc=False):
    # Linear statistics use the five actual observations. Nonlinear ratios use
    # leave-one-seed pseudovalues so their interval targets the pooled estimator.
    keys=['window','stage','arm']+(['dc'] if dc else [])
    groups=seeds.groupby(keys)
    assert groups.size().eq(5).all()
    raw=seeds.drop(columns='seed').groupby(keys).mean(numeric_only=True)
    sample=seeds.set_index(keys+['seed']).select_dtypes('number')
    if dc:return raw.reset_index(),sample.reset_index()
    agg=derive(raw)
    means=sample.groupby(level=keys).transform('mean')
    omit=derive((5*means-sample)/4)
    ratio_cols=agg.columns.difference(raw.columns)
    sample[ratio_cols]=5*derive(means)[ratio_cols]-4*omit[ratio_cols]
    return agg.reset_index(),sample.reset_index()

def intervals(avg,pseudo,dc=False):
    keys=['window','arm']+(['dc'] if dc else [])
    cols=avg.columns.drop(keys+['stage'])
    def view(f,stage,extra):
        return f[f.stage.eq(stage)].set_index(keys+extra)[cols].sort_index()
    def tab(mean,x):
        vals=x.groupby(level=keys)
        n=vals.count();sd=vals.std().where(n.eq(5))
        bound=T95*sd/np.sqrt(5)
        def series(d,label):
            return d.rename_axis('metric',axis=1).stack(future_stack=True).rename(label)
        return pd.concat([series(mean,'mean'),series(sd,'sd'),series(mean-bound,'lo'),
                          series(mean+bound,'hi'),series(n,'n')],axis=1).reset_index()
    ci=[];diff=[]
    for s in STAGES:
        ci.append(tab(view(avg,s,[]),view(pseudo,s,['seed'])).assign(stage=s))
    for prev,now in PAIR:
        d=view(avg,now,[])-view(avg,prev,[])
        x=view(pseudo,now,['seed'])-view(pseudo,prev,['seed'])
        diff.append(tab(d,x).assign(before=prev,stage=now))
    return pd.concat(ci,ignore_index=True),pd.concat(diff,ignore_index=True)

def games(c,out):
    u=c[c.stage.isin(['old','full']) & ~c.arm.eq('ewa')].copy()
    rot=u.arm.str.contains('_dc')
    u['own']=u.arm.str.split('_').str[0]
    u['others']=np.where(rot,u.own.map({'park':'fp','fp':'park'}),u.own)
    u['rest_profit']=u.groupby(['stage']+KEY).profit.transform('sum')-u.profit
    u=u[~rot | u.arm.str[-1].eq(u.dc.astype(str))]
    idx=['stage','window','seed','layout','dc']
    assert len(u)==2400 and u.groupby(idx).size().eq(4).all()
    fields='profit rest_profit public_n public_rev public_fine public_electricity public_margin gpu_util electricity fines sold bought'.split()
    w=u.pivot(index=idx,columns=['own','others'],values=fields)
    assert not w.isna().any().any()
    pair=pd.DataFrame(index=w.index)
    for opp in ('park','fp'):
        for own in ('park','fp'):pair[f'{own}_vs_{opp}']=w['profit',own,opp]
        for col in fields:pair[f'delta_{col}_vs_{opp}']=w[col,'fp',opp]-w[col,'park',opp]
    path=pair.reset_index()
    seed=path.drop(columns='layout').groupby(['stage','window','seed','dc'],as_index=False).mean()
    center=seed.drop(columns='seed').groupby(['stage','window','dc'],as_index=False).mean()
    parts=[]
    for level,z in [('layout',path),('seed',seed),('center',center)]:
        a=z.delta_profit_vs_park
        b=z.delta_profit_vs_fp
        z['min_gap']=np.minimum(abs(a),abs(b))
        z['max_gap']=np.maximum(abs(a),abs(b))
        counts=[]
        for threshold in (0,1,5,10):
            name=f'flip_{threshold}'
            z[name]=(a*b<0)&(z.min_gap>threshold+1e-7)
            counts.append(name)
        z['fp_better_both']=(a>1e-7)&(b>1e-7)
        z['park_better_both']=(a< -1e-7)&(b< -1e-7)
        z['value_of_type']=np.where(z.flip_0,z.min_gap/2,0.)
        z.to_csv(out/f'response_{level}.csv',index=False)
        g=z.groupby(['window','stage'])
        r=g[counts+['fp_better_both','park_better_both']].sum()
        r['n']=g.size()
        r['median_max_gap']=g.max_gap.median()
        r['mean_value']=g.value_of_type.mean()
        parts.append(r.reset_index().assign(level=level))
    games=pd.concat(parts,ignore_index=True)
    groups=[]
    for opp in ('park','fp'):
        z=seed[['stage','window','seed','dc']].copy()
        z['opponents']=opp
        for col in fields:
            z[col+'_change']=seed[f'delta_{col}_vs_{opp}']
        groups.append(z)
    switch=pd.concat(groups)
    keys=['window','stage','opponents']
    weekly=switch.drop(columns='dc').groupby(keys+['seed'],as_index=False).mean()
    both=weekly.assign(window=weekly.window.str.split().str[0]).groupby(keys+['seed'],as_index=False).mean()
    all_seeds=pd.concat([weekly,both])
    all_seeds.to_csv(out/'switch_seeds.csv',index=False)
    z=all_seeds.drop(columns='seed').groupby(keys)
    tbl=z.mean()
    tbl['profit_sd']=z.profit_change.std()
    err=T95*tbl.profit_sd/np.sqrt(5)
    tbl['profit_lo']=tbl.profit_change-err
    tbl['profit_hi']=tbl.profit_change+err
    return games,tbl.reset_index(),seed

HEAD = 'window stage arm '
MAIN = HEAD+'profit profit_total public_margin public_rev public_fine public_electricity unit_award budget_unit_signed public_pct_receipts award_rate public_multi_rate tied_pct above_budget_rate public_coverage coverage gpu_util delivery_cost'
BOOK = HEAD+'public_n awarded public_bid_h public_budget lost_unsigned price_gap local_rev public_rev public_fine public_electricity public_margin public_pre_fine margin_per_award unit_award budget_unit_signed break_even_unit fine_pct positive_pct public_pct_receipts'
FUNNEL = HEAD+'jobs public_n public_reg no_registration public_multi public_4 public_bids awarded rejected above_budget public_ties public_on public_positive award_rate public_multi_rate tied_pct above_budget_rate public_coverage'
DC = HEAD+'dc gpus local_n public_n public_bids local_rev public_rev public_fine public_electricity public_margin sold bought credit_in credit_out electricity transfer auction fines profit gpu_util'
METRICS = set((MAIN+ ' '+BOOK+' '+FUNNEL+' peak multi_rate ontime workshare fines electricity trades auction transfer').split())

def workbook(root,avg,dc,seed,ci,diff,dc_diff,game,switch,resp):
    from arena_v6.half_market.publish import labels
    names=dict(labels,stage='当前阶段',before='参照阶段',profit='单家利润',public_bid_h='签约计费卡时',
        public_budget='公共预算',lost_unsigned='未签预算',price_gap='已签折让',public_pre_fine='公共扣电费后收入',
        margin_per_award='每笔成交直接收益',break_even_unit='每计费卡时罚金加电费',fine_pct='公共罚金 / 收入 %',
        positive_pct='直接盈利占成交 %',award_rate='公共成交率 %',public_multi_rate='公共多方率 %',
        above_budget_rate='公共超预算率 %',public_coverage='公共工作量覆盖率 %',workshare='公共到达卡时占比 %',
        public_ties='公共抽签成交',public_bids='公共有效报价数',rejected='公共未签',no_registration='无人报名',
        ontime='按时订单率 %',gpus='卡数',credit_in='代工赔款收入',credit_out='代工赔款支出',
        rest_profit_change='另三家利润差合计',profit_sd='利润差标准差',n='样本数',park_vs_park='Park 对 Park',
        fp_vs_park='FP 对 Park',park_vs_fp='Park 对 FP',fp_vs_fp='FP 对 FP',delta_profit_vs_park='对手 Park 时差额',
        delta_profit_vs_fp='对手 FP 时差额',min_gap='较小绝对差',value_of_type='识别对手价值',public_n_change='公共中标数差')
    for col in switch:
        if col.endswith('_change') and col not in names:names[col]=names[col[:-7]]+'差'
    notes=[
        ('实验范围','D 组均衡 GPU，每周按笔数抽取一半公共订单，奇数向下取整。新旧均为从到达重跑的对应场景，旧组读取保留结果。'),
        ('阶段','旧组 → 按成交金额计罚 → 披露罚则并使用历史时长评估风险 → 分市场记录报价和更新学习 → 改用公共客户报价空间。'),
        ('汇总','周内同一种子的 GPU 布局等权，数据集行表示两周等权的每周均值。种子 101–105 等权。每周结果单列。'),
        ('金额','单位 AUD，市场表的公共款项、总利润按四家合计，单家利润为每家平均。逐中心按各家实际账本。'),
        ('价格','AUD / 计费 GPU·h。成交价及对应原预算价分别用签约金额、签约前预算除签约计费卡时。比值按等权汇总后的金额和卡时计算。'),
        ('公共直接收益','公共收入减公共罚金及归属于该任务的增量电费。未分摊空载电费、其他业务成本和机会成本。正收益笔数阈值为 1e-7 AUD。'),
        ('漏斗','成交率、多方率、超预算率以公共到达为分母，多方要求至少两份有效报价。抽签占比以已成交为分母。覆盖率按原始到达卡时。'),
        ('统计','95% 区间使用五个配对种子和 t(4)。金额比值和抽签等合并比率用删一种子的伪值估计标准差。种子不代表独立时间段。'),
        ('阶段差','取当前阶段减参照阶段。率差为百分点，区间未校正多重比较。明细 CSV 保留全部指标，零分母显示 NA。'),
        ('单家换报价','另三家报价类型固定，轮流把一家从 Park 换成 FP。四个目标先等权平均，利润差和同一订单轨迹配对。'),
        ('对手改变','比较另三家均用 Park 和均用 FP。策略反转表示两种环境下目标中心更赚钱的方法不同。阈值要求两边绝对差均超过该金额。'),
        ('对手价值','假定两种对手类型等可能，提前识别的事后价值为反转时较小绝对差的一半，未反转为零。只比较 Park 与 FP。')]
    def show(d,cols=None,center=False):
        y=(d[cols.split()] if cols else d).copy()
        for col in ['stage','before']:
            if col in y:y[col]=y[col].map(TITLE)
        for col in ['arm','opponents']:
            if col in y:y[col]=y[col].replace({'fp':'FP','park':'Park','ewa':'EWA'})
        if 'level' in y:y.level=y.level.replace({'layout':'逐布局','seed':'逐种子','center':'逐中心均值'})
        h=names|({'public_n':'本站公共中标'} if center else {})
        if 'metric' in y:y.metric=y.metric.replace(h)
        return y.rename(columns=h)
    def cut(d):
        return d[d.metric.isin(METRICS) & d.window.isin(DATASETS)]
    def changes(d,center=False):
        return show(cut(d),'window before stage arm '+('dc ' if center else '')+'metric mean sd lo hi n',center)
    sheets=[
        ('口径',pd.DataFrame(notes,columns=['项目','说明'])),
        ('两周等权',show(avg[avg.window.isin(DATASETS)],MAIN)),
        ('分窗口',show(avg[avg.window.isin(WEEKS)],MAIN)),
        ('公共单漏斗',show(avg,FUNNEL)),('公共单账本',show(avg,BOOK)),
        ('逐中心',show(dc,DC,True)),('相邻与总变化',changes(diff)),
        ('单家换报价',show(switch)),('对手改变',show(game)),
        ('策略反转明细',show(resp,'window stage seed dc park_vs_park fp_vs_park park_vs_fp fp_vs_fp delta_profit_vs_park delta_profit_vs_fp flip_0 flip_1 flip_5 flip_10 min_gap value_of_type')),
        ('均值和区间',show(cut(ci),'window stage arm metric mean sd lo hi n')),
        ('逐中心变化',changes(dc_diff,True)),('逐种子',show(seed,HEAD+'seed '+MAIN[len(HEAD):]))]
    doc=root/'公共报价与履约对照.xlsx'
    with pd.ExcelWriter(doc,engine='xlsxwriter') as writer:
        book=writer.book
        header=book.add_format(dict(font_color='white',bg_color='#115469',bold=True,valign='vcenter'))
        num=book.add_format({'num_format':'#,##0.0000;[Red](#,##0.0000);0'})
        desc=book.add_format({'text_wrap':True,'valign':'vcenter'})
        for i,(title,frame) in enumerate(sheets):
            frame.to_excel(writer,sheet_name=title,header=False,index=False,startrow=1,na_rep='NA')
            ws=writer.sheets[title]
            ws.write_row(0,0,list(frame),header)
            ws.set_row(0,28)
            ws.set_tab_color('#107568' if i<6 else '#136A9F')
            ws.freeze_panes(1,1 if i==0 else 3)
            if i==0:
                ws.set_column(0,0,22);ws.set_column(1,1,110,desc)
                for j in range(1,len(frame)+1):ws.set_row(j,40)
                continue
            ws.autofilter(0,0,len(frame),len(frame.columns)-1)
            for j,key in enumerate(frame):
                width=max(15,len(key)*2+5,27 if key in ['当前阶段','参照阶段','评价指标'] else 0)
                ws.set_column(j,j,width,num if frame[key].dtype.kind=='f' else None)
    check=load_workbook(doc,read_only=True)
    try:
        assert check.sheetnames==[n for n,_ in sheets]
        for title,f in sheets:
            assert check[title].max_row==len(f)+1 and check[title].max_column==len(f.columns)
        assert np.isclose(check['两周等权']['D2'].value,sheets[1][1].iloc[0,3])
    finally:check.close()
    print(doc.resolve())

def main(root):
    m,c=aligned(root)
    out=root/'summary'
    out.mkdir(exist_ok=True)
    a=m[m.arm.isin(HOM)].copy()
    a['multi_rate']=100*ratio(a.multi,a.jobs)
    a['workshare']=100*ratio(a.public_h,a.reference_h)
    a['public_coverage']=100*ratio(a.public_ontime_h,a.public_h)
    for name,field in [('public_multi_rate','public_multi'),('award_rate','awarded'),('above_budget_rate','above_budget')]:
        a[name]=100*ratio(a[field],a.public_n)
    seeds=by_seed(a,['stage','arm'])
    avg,pseudo=estimates(seeds)
    ci,diff=intervals(avg,pseudo)
    dc_seeds=by_seed(c[c.arm.isin(HOM)],['stage','arm','dc'])
    dc,dc_pseudo=estimates(dc_seeds,True)
    dc_ci,dc_diff=intervals(dc,dc_pseudo,True)
    game,switch,resp=games(c,out)
    tables=dict(by_method=avg,by_center=dc,paired_layout=a,paired_seed=derive(seeds),center_seed=dc_seeds,
                uncertainty=ci,paired_delta=diff,uncertainty_dc=dc_ci,paired_delta_dc=dc_diff,game=game,switch=switch)
    order=dict(window=DATASETS+WEEKS,stage=STAGES,arm=HOM,before=STAGES)
    for name,d in tables.items():
        keys=[k for k in [*order,'dc','seed','layout','metric'] if k in d]
        d.sort_values(keys,key=lambda s:s.map({v:i for i,v in enumerate(order[s.name])}) if s.name in order else s,
                      inplace=True,kind='stable')
        d.to_csv(out/(name+'.csv'),index=False)
    workbook(root,avg,dc,tables['paired_seed'],ci,diff,dc_diff,game,switch,resp)
    print('PASS',len(m),'matched runs,',len(c),'center ledgers,',len(avg),'method means,',len(diff),'contrasts')

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('results',type=Path)
    main(cli.parse_args().results)
