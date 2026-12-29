"""Paired secondary controls and a cash bridge. No calibration against realized profit."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import t
from openpyxl import load_workbook

KEY=['stage','window','seed','arm']
VALUES='profit coverage gpu_util trades multi ask bid_count fines electricity auction transfer unstarted terminated'.split()
TITLES=dict(zip(VALUES,'每家利润AUD 按时工作量覆盖pp GPU利用率pp 成交单 多方竞价单 询价单 有效报价 市场罚金AUD 市场电费AUD 市场询价费AUD 市场传输费AUD 未启动单 终止单'.split()))
NAMES={'markup':'加价25%','fp':'FP','park':'Park','ewa':'EWA'}
def compare(left,right,contrast):
    a=left.set_index(KEY,verify_integrity=True)
    b=right.set_index(KEY,verify_integrity=True).loc[a.index]
    np.testing.assert_array_equal(a.jobs,b.jobs)
    np.testing.assert_allclose(a.reference_h,b.reference_h)
    d=a[VALUES]-b[VALUES]
    np.testing.assert_allclose(d.profit,-d[['fines','electricity','auction','transfer']].sum(axis=1)/4,atol=1e-7)
    return d.reset_index().assign(experiment=contrast)
def summarize(x):
    result=[]
    for (e,arm,stage),rows in x.groupby(['experiment','arm','stage']):
        for ds,z in rows.groupby(rows.window.str.split().str[0]):
            assert z.window.nunique()==2 and len(z)==10
            for key,p in [(ds,z),*z.groupby('window')]:
                m=p.groupby('seed')[VALUES].mean()
                assert len(m)==5
                for name in VALUES:
                    mean=m[name].mean()
                    sd=m[name].std()
                    err=sd*t.ppf(.975,4)/np.sqrt(5)
                    result.append(dict(experiment=e,arm=arm,stage=stage,scope=key,metric=name,delta=mean,sd=sd,lo=mean-err,hi=mean+err))
    return pd.DataFrame(result)
def main(root,out):
    def read(k):return pd.read_csv(root/k/'market_seeds.csv')
    main=read('archive')
    a=read('alternates')
    b=read('depth_one')
    std=main.query('arm in @NAMES').copy()
    baseline=std[std.stage=='control']
    f=std[std.stage=='full']
    first=std.query("stage in ['full','batch'] and arm=='markup'")
    pairs=pd.concat([compare(a,f,'改选时段减首选被拒即退出'),compare(first,b,'每次最多六单减最多一单'),
                     compare(f,baseline.assign(stage='full'),'全开减原版'),
                     compare(a,baseline.assign(stage='full'),'全开含改选减原版')],ignore_index=True)
    out.mkdir(parents=True,exist_ok=False)
    measures=summarize(pairs)
    measures.to_csv(out/'effects.csv',index=False)
    pairs.to_csv(out/'pairs.csv',index=False)
    alt=a.groupby(['arm','window'])[['first_blocked','alternative_feasible','alternate_bids','alternate_wins','bid_count','multi','trades']].mean()
    alt['net_trade_difference']=alt.trades-f.groupby(['arm','window']).trades.mean()
    alt.reset_index().to_csv(out/'slots.csv',index=False)
    bridge=pairs[pairs.experiment=='全开减原版'].copy()
    bridge=bridge.groupby([bridge.window.str.split().str[0].rename('scope'),'arm'])[['profit','fines','electricity','transfer','auction']].mean()
    bridge.iloc[:,1:]*=-.25
    bridge.reset_index().to_csv(out/'profit_bridge.csv',index=False)
    m=measures.replace({'arm':NAMES,'metric':TITLES,'stage':{'batch':'仅排程','full':'三项全开'}}).copy()
    m.columns=['实验','报价方法','环境','统计范围','指标与单位','配对差','种子标准差','95%下界','95%上界']
    c=bridge.reset_index().replace({'arm':NAMES})
    c.columns=['数据集','报价方法','每家利润差','少付罚金','少付电费','少付传输费','少付询价费']
    s=alt.reset_index().replace({'arm':NAMES})
    s.columns=['报价方法','窗口','首选被拦','有备选时隙','备选报名','备选中标','有效报价','多方竞价单','成交单','市场成交净差']
    note=pd.DataFrame({'统计口径':['报价以卖方次计，成交按订单计。备选中标可能挤掉其他卖方，成交净差还包含后续队列变化。',
        '新调度器分别限制一次最多改 1 单或 6 单，单独衡量扩大搜索范围的影响。',
        '利润桥接单位为 AUD/中心/周。正数表示节约，负数表示新增支出。内部结算相抵，客户收入成对相同。',
        '数据集按两周等权。配对区间使用五个种子，反映同一批订单上的分配差异，未校正多重比较。']})
    with pd.ExcelWriter(out/'diagnostics.xlsx',engine='xlsxwriter') as writer:
        for title,tab in [('改选效果',s),('全开利润分解',c),('配对统计',m),('读表说明',note)]:
            tab.to_excel(writer,sheet_name=title,index=False)
            sh=writer.sheets[title]
            sh.freeze_panes(1,1);sh.autofilter(0,0,len(tab),len(tab.columns)-1)
            fmt=writer.book.add_format({'num_format':'#,##0.0000;[Red](#,##0.0000)'})
            sh.set_column(0,len(tab.columns)-1,20,fmt)
            sh.set_column(0,0,115 if title=='读表说明' else 37)
            if title=='配对统计':sh.set_column(4,4,27)
    w=load_workbook(out/'diagnostics.xlsx',read_only=True)
    assert w['配对统计'].max_row==len(m)+1
    w.close()
    print(s.loc[s['报价方法']=='加价25%'].to_string(index=False));print(c.round(4).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    main(a.root,a.out)
