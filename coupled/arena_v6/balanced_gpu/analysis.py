"""Paired statistics. Average remainder placements inside a seed before comparing."""
from pathlib import Path
from argparse import ArgumentParser
import numpy as np
import pandas as pd
from scipy.stats import t
from openpyxl import load_workbook

HERE=Path(__file__).resolve().parent
LABEL={'original':'原分配','balanced':'总数不变均分','strict':'严格同卡数','lock_cpu':'均分且固定原CPU'}
METHOD={'park':'Park','ewa':'EWA','fp':'FP','markup':'加价25%'}
INDEX=['window','arm','seed','layout']
M='profit coverage gpu_util site_gap trades multi multi_of_all ask bid_count trade_pct jobs reference_h busy_h capacity_h ontime_h delivery_cost electricity fines unstarted terminated planned_overload measured_after_pct'.split()
C='profit gpus cpus orders gpu_util coverage buy_n sell_n bid_count electricity fines bought sold'.split()

def scopes(df,hw,cols,center=False):
    add=['dc'] if center else []
    by=['window','arm','seed','scheme']+add
    joined=df.merge(hw,on=['window','layout'],validate='m:1')
    groups=[]
    for k in LABEL:
        tag=k
        # In both Alibaba windows CPU resources never change under either rule.
        keep=joined[k] if k!='lock_cpu' else joined.lock_cpu | (joined.window.str.startswith('Alibaba') & joined.balanced)
        groups.append(joined[keep].assign(scheme=tag))
    expanded=pd.concat(groups)
    r=expanded.groupby(by)[cols].mean().reset_index()
    assert len(r)==4*4*5*4*(4 if center else 1)
    r['dataset']=r.window.str.split().str[0]
    ds=r.groupby(['dataset','arm','seed','scheme']+add)[cols].mean().reset_index().rename(columns={'dataset':'window'})
    out=pd.concat([r.drop(columns='dataset'),ds],ignore_index=True)
    ref=out.query("scheme=='original'").drop(columns='scheme')
    dims=['window','arm','seed']+add
    paired=out.merge(ref,on=dims,suffixes=('','_old'),validate='m:1')
    delta=paired[by].copy()
    for f in cols:
        delta[f]=paired[f]-paired[f+'_old']
    return out,delta

def summarize(x,cols,center=False):
    keys=['window','arm','scheme']+(['dc'] if center else [])
    g=x.groupby(keys)[cols]
    assert g.size().eq(5).all()
    mu=g.mean()
    sd=g.std()
    err=t.ppf(.975,4)*sd/np.sqrt(5)
    return pd.concat([mu,sd.add_suffix('_sd'),(mu-err).add_suffix('_lo'),(mu+err).add_suffix('_hi')],axis=1).reset_index()

def display(tab):
    labels={'window':'数据窗口','arm':'方法','scheme':'硬件配置','profit':'每家利润 AUD','coverage':'按时工作量覆盖 %',
            'gpu_util':'GPU利用率 %','site_gap':'四站利用率极差 pp','trades':'全市场成交单','multi':'多方有效报价单','multi_of_all':'多方报价占比 %',
            'delivery_cost':'单位按时成本','electricity':'电费 AUD','fines':'客户罚金 AUD','unstarted':'未启动单','terminated':'终止单',
            'busy_h':'实际占用卡时','capacity_h':'可用卡时','gpus':'GPU数','cpus':'CPU槽位','orders':'签约单','buy_n':'委托单','sell_n':'承接单',
            'bid_count':'有效报价数','dc':'中心','seed':'种子','planned_overload':'计划越限 %','jobs':'订单','bought':'委托付款','sold':'承接收入',
            'measured_after_pct':'实际越限 %','ask':'询价单','reference_h':'原始卡时','ontime_h':'按时卡时','trade_pct':'成交占全部 %'}
    d=tab.replace({'scheme':LABEL,'arm':METHOD})
    def name(c):
        for end,text in [('_sd',' 标准差'),('_lo',' 95%下界'),('_hi',' 95%上界')]:
            if c.endswith(end):
                return labels.get(c[:-3],c[:-3])+text
        return labels.get(c,c)
    if 'dc' in d:
        labels['profit']='本站利润 AUD'
    d.columns=list(map(name,d.columns))
    return d

def main(root):
    base=root/'data'
    h=pd.read_csv(base/'layouts.csv')
    m=pd.read_csv(base/'market.csv')
    c=pd.read_csv(base/'centers.csv')
    assert len(m)==620 and len(c)==2480 and m.matched_v6.sum()==80
    assert m.measured_after_pct.max()==0 and not m.duplicated(INDEX).any()
    c['occupied']=c.gpu_util*c.gpus*168/100
    a=c.groupby(INDEX).sum(numeric_only=True)
    b=m.set_index(INDEX).sort_index()
    np.testing.assert_allclose(a.profit/4,b.profit,atol=1e-7)
    np.testing.assert_allclose(a.occupied,b.busy_h,atol=1e-7)
    np.testing.assert_allclose(a.gpus*168,b.capacity_h)
    np.testing.assert_allclose(a.bought,a.sold,atol=1e-7)
    np.testing.assert_array_equal(a.sell_n,b.trades)
    z,q=scopes(m,h,M)
    r,s=scopes(c,h,C,True)
    assert q.query("scheme=='balanced'").capacity_h.eq(0).all()
    u,d=summarize(z,M),summarize(q,M)
    v,w=summarize(r,C,True),summarize(s,C,True)
    # Complement system means by comparing each four-site profile before pooling.
    revenue=c.groupby(['window','seed','dc']).revenue.agg(['min','max'])
    np.testing.assert_allclose(revenue['min'],revenue['max'],atol=1e-8)
    out=root/'summary'
    out.mkdir(exist_ok=False)
    for k,x in dict(market=u,paired=d,centers=v,center_paired=w,seed_levels=z,seed_changes=q,center_seed_levels=r).items():
        x.to_csv(out/(k+'.csv'),index=False)
    cols='window arm scheme profit coverage gpu_util site_gap trades multi multi_of_all delivery_cost electricity fines unstarted terminated planned_overload measured_after_pct'.split()
    dc_cols=['window','arm','scheme','dc']+C
    diffs=['window','arm','scheme']+[k+suf for k in ['profit','coverage','gpu_util','site_gap','trades','multi'] for suf in ['','_sd','_lo','_hi']]
    notes=pd.DataFrame({'统计说明':['同一方法、同一窗口与种子下，各组相对原配置计算差值。百分数之差以百分点计。',
       '总数不变均分组穷举每一种余卡归属并等权汇总。不同余卡归属不算独立样本。每条轨迹的物理卡数始终为整数。',
       '严格同卡数组取各周总量向上补至 4 的整数倍。Kestrel 各家 28 卡，Alibaba 各家 2 卡，含扩容效果。',
       '按原公式重算配套 CPU、空载功率和服务线路额度。固定原 CPU 组保留各站原 CPU 槽位，Alibaba 的 CPU 约束在两种规则下相同。',
       '站点极差先在每条回放内计算最高与最低 GPU 利用率的差，再取平均。市场利用率按整周实际卡时合计除以可用卡时。',
       '5 个配对种子先在每个窗口内均分余卡方案，再在各数据集的两周等权平均。区间仅反映种子波动，未进行多重比较校正。',
       '两家及以上提交有效报价记多方报价，不保证成交。报价方法在四个中心一致，沿用原始 V6 full 三项经营规则。',
       '利润按四站平均每周 AUD 计，含固定清尾电费。正式期 168 小时，预热 24 小时，清尾 192 小时。']})
    with pd.ExcelWriter(out/'balanced.xlsx',engine='xlsxwriter') as writer:
        for name,x in [('两周均值',display(u[u.window.isin(['Kestrel','Alibaba'])][cols])),('逐周结果',display(u[~u.window.isin(['Kestrel','Alibaba'])][cols])),
                ('配对差及区间',display(d[d.scheme!='original'][diffs])),('各中心',display(v[dc_cols])),('各中心配对差',display(w[w.scheme!='original'][dc_cols])),
                ('种子明细',display(z[cols+['seed']])),('硬件参数',h),('统计说明',notes)]:
            x.to_excel(writer,sheet_name=name,startrow=1,header=False,index=False)
            sh=writer.sheets[name]
            wb=writer.book
            fmt=wb.add_format({'num_format':'#,##0.000;[Red](#,##0.000)'})
            head=wb.add_format({'bold':True,'bg_color':'#173B53','font_color':'#FFFFFF','text_wrap':True,'valign':'vcenter'})
            sh.write_row(0,0,x.columns,head);sh.set_row(0,35)
            sh.freeze_panes(1,min(3,len(x.columns)));sh.autofilter(0,0,len(x),len(x.columns)-1)
            if name=='统计说明':
                sh.set_column(0,0,118,wb.add_format({'text_wrap':True}))
                for n in range(len(x)):sh.set_row(n+1,36)
            else:
                sh.set_column(0,2,24);sh.set_column(3,len(x.columns)-1,20 if name!='硬件参数' else 30,fmt)
    wb=load_workbook(out/'balanced.xlsx',read_only=True)
    assert wb['逐周结果'].max_row==65 and wb['各中心'].max_row==385
    wb.close()
    print(u[u.window.isin(['Kestrel','Alibaba']) & u.scheme.ne('lock_cpu')][cols[:9]].round(3).to_string(index=False))
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('root',type=Path,nargs='?',default=HERE)
    main(p.parse_args().root)
