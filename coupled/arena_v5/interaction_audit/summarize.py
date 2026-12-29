from pathlib import Path
import sys
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from scipy.stats import t

def export(root):
    s=pd.read_csv(root/'summary.csv')
    d=pd.read_csv(root/'paired.csv')
    x=pd.read_csv(root/'payoffs.csv')
    assert len(x)==320 and len(d)==80 and len(s)==16
    for o in ('markup','fp'):
        np.testing.assert_allclose(d['fp_vs_'+o]-d['markup_vs_'+o],d['profit_'+o],atol=1e-7)
    fee=d[['profit_markup','profit_fp']].abs().min(axis=1)
    assert d.flip.eq((d.profit_markup*d.profit_fp<0)&fee.gt(1e-7)).all()
    z=d.assign(min_gap=fee)
    counts=[]
    for name,group in [('全部',z),*z.groupby('window')]:
        for th in (1e-7,1,5,10):
            n=(group.flip & group.min_gap.gt(th)).sum()
            counts.append([name,th,len(group),n,100*n/len(group)])
    dims=pd.DataFrame(counts,columns=['窗口','两环境下各自的最低利润差 AUD','配对数','较优策略反转数','占比 %'])
    labels={'window':'窗口','seed':'种子','dc':'目标中心','markup_vs_markup':'加价对加价','fp_vs_markup':'FP 对加价','markup_vs_fp':'加价对 FP','fp_vs_fp':'FP 对 FP','profit_markup':'对手加价时 FP 增益','profit_fp':'对手 FP 时 FP 增益','interaction':'两种增益之差','interaction_lo':'差值区间下界','interaction_hi':'差值区间上界','flip':'反转标记或比例','others_markup':'其余三站利润变化','total_markup':'总利润变化','other_ask_flips_markup':'其余三站询价决定变化数','coverage_markup':'覆盖率变化 pp','util_markup':'利用率变化 pp','ontime_h_markup':'按时卡时变化'}
    def short(frame):
        return frame[[k for k in labels if k in frame]].rename(columns=labels)
    out=root/'interaction.xlsx'
    assert not out.exists()
    with pd.ExcelWriter(out,engine='xlsxwriter') as writer:
        for k,df in [('各站五种子均值',short(s)),('反转频率',dims),('逐种子对照',short(d)),('完整收益矩阵',x)]:
            df.to_excel(writer,index=False,sheet_name=k)
            w=writer.sheets[k];w.freeze_panes(1,2);w.set_column(0,len(df.columns)-1,23)
            w.autofilter(0,0,len(df),len(df.columns)-1)
    book=load_workbook(out,read_only=True)
    assert [sh.max_row for sh in book]==[17,21,81,321]
    book.close()
    print(dims.head(4).to_string(index=False))

if __name__=='__main__':export(Path(sys.argv[1]))
