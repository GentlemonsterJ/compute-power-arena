"""Expose the four paths behind one illustrative change of preference."""
from pathlib import Path
from argparse import ArgumentParser
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt, font_manager
from openpyxl import load_workbook

def main(root):
    rows=[]
    turns=[]
    jobs=[]
    for team,me,them in [('archive/control',0,0),('solo/full',1,0),('solo/full',0,1),('archive/full',1,1)]:
        profile='markup' if me==them else ('rights_dc3' if me else 'others_dc3')
        path=root/team/'kestrel_288/103'/profile
        frames={x:pd.read_parquet(path/(x+'.parquet')) for x in ['jobs','centers','grid','ledger']}
        meta={'DC3启用':me,'另三家启用':them}
        c=frames['centers']
        r=c.loc[c.dc==2].iloc[0]
        rows.append(dict(**meta,本站利润=r.profit,其余三家利润=c.profit.sum()-r.profit,客户收入=r.revenue,执行收入=r.sold,
            外包付款=r.bought,电费=r.electricity,客户罚金=r.fines,询价费=r.auction,传输费=r.transfer,收赔款=r.credit_in,付赔款=r.credit_out))
        g=frames['grid'].query('q>=0').copy()
        meter=g[['q','hour','price3','busy_h3','bill3','backup_mw','dc_mw']].copy()
        ledger=frames['ledger'].loc[lambda x:x.dc==2].copy()
        ledger['delta']=ledger.amount*np.where(ledger['item'].isin(['revenue','credit_in','sold']),1,-1)
        # Electricity appears once at the close of the interval. The ledger includes the tail.
        ledger=ledger.groupby('time',as_index=False).delta.sum().sort_values('time')
        ledger['cumulative_profit']=ledger.delta.cumsum()
        meter=pd.merge_asof(meter.assign(close=meter.hour+.25),ledger,left_on='close',right_on='time',direction='backward')
        assert np.isclose(meter.cumulative_profit.iloc[-1],r.profit)
        turns.append(meter.drop(columns=['time','delta']).assign(**meta))
        j=frames['jobs'].query('arrival>=0').copy()
        j['owner']+=1
        j['executor']+=1
        j=j[['job_id','arrival','owner','executor','asked','outsourced','start','end','settled','status','payment','credit','fine','revisions']].sort_values('arrival')
        jobs.append(j.assign(**meta))
    s=pd.DataFrame(rows)
    d=pd.read_csv(root/'unilateral/paired.csv').query("stage=='full'")
    m=d.query("window=='Kestrel W1' and dc==3").sort_values('seed')
    eg=m[m.seed.eq(103)].iloc[0]
    np.testing.assert_allclose(s.本站利润,eg[['off_vs_off','on_vs_off','off_vs_on','on_vs_on']].to_numpy(float))
    note=pd.DataFrame({'口径':['Kestrel W1，种子 103，DC3 举例。四家始终按成本加价 25%。全样本见经营策略对照表。',
        '1 代表同一中心同时采用预留、对外额度和联合排程。0 沿用 V5，仍可正常交易和单笔调度。',
        '金额为 AUD。q 从 0 开始，hour 为本刻钟开始时刻。累计利润含 close 时点新事件，电费按期末入账。',
        '订单页 owner 和 executor 使用 1 至 4，原始 Parquet 用 0 至 3。0 至 168 小时正式到达，后续 192 小时清尾。']})
    with pd.ExcelWriter(root/'example.xlsx',engine='xlsxwriter') as writer:
        for key,frame in [('DC3四组账本',s),('每刻钟',pd.concat(turns)),('逐单结果',pd.concat(jobs)),('解释',note)]:
            frame.to_excel(writer,sheet_name=key,index=False)
            sheet=writer.sheets[key]
            sheet.set_column(0,len(frame.columns)-1,110 if key=='解释' else 18)
            sheet.freeze_panes(1,2 if key!='解释' else 0)
            sheet.autofilter(0,0,len(frame),len(frame.columns)-1)
    book=load_workbook(root/'example.xlsx',read_only=True)
    assert book['逐单结果'].max_row==6641 and book['每刻钟'].max_row==5761
    book.close()
    for w in (400,700):
        path=Path(__file__).resolve().parents[1]/'shared_grid/fonts'/f'noto{w}.ttf'
        font_manager.fontManager.addfont(str(path))
    ink='#153348'; gray='#607688'; blue='#17678A'; red='#BB512F'
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(path)).get_name(),
                         'axes.unicode_minus':False,'font.size':11,'text.color':ink,'xtick.color':gray,'ytick.color':gray})
    fig=plt.figure(figsize=(12.8,6.8),facecolor='white')
    fig.text(.05,.918,'同一家中心会因对手改变经营方式而改变选择吗？',fontsize=20,weight='bold')
    fig.text(.05,.86,'四家始终采用同一种报价方法。图中每个差值都比较目标中心启用三项经营规则与沿用原规则的周利润。',color=gray)
    ax=fig.add_axes([.075,.232,.39,.49])
    ax2=fig.add_axes([.587,.232,.38,.49])
    for a in [ax,ax2]:
        for sp in a.spines.values():sp.set_visible(False)
        a.tick_params(length=0,pad=6)
        a.axhline(0,color='#8295A1',lw=1)
    fig.text(.05,.775,'全部 80 组配对',weight='bold',fontsize=14)
    fig.text(.565,.775,'Kestrel 第一周的 DC3，逐种子对照',weight='bold',fontsize=14)
    for _,r in d.iterrows():
        flip=r.flip_0
        ax.plot([0,1],[r.gain_off,r.gain_on],color=red if flip else '#94B6C6',alpha=.80 if flip else .46,lw=1.2 if flip else 1.,zorder=2 if flip else 1)
    ax.set_xticks([0,1],['其他三家沿用原规则','其他三家启用新规则'])
    ax.set_ylabel('目标中心利润变化（AUD）',color=gray)
    ax.set_xlim(-.15,1.15)
    xx=np.arange(len(m))
    for dx,k,color,label in [(-.18,'gain_off',blue,'其他三家沿用原规则'),(.18,'gain_on',red,'其他三家启用新规则')]:
        bars=ax2.bar(xx+dx,m[k],width=.34,color=color,label=label)
        ax2.bar_label(bars,fmt='%+.1f',padding=3,fontsize=9)
    ax2.set_xticks(xx,[str(n) for n in m.seed])
    ax2.set_ylim(-38,146)
    ax2.set_xlabel('配对种子',color=gray)
    ax2.legend(ncol=2,frameon=False,loc='upper left',bbox_to_anchor=(-.035,1.07),fontsize=9)
    fig.text(.05,.100,f'橙线表示偏好反转，共 {d.flip_0.sum()} 组。两边利润差都超过 5 AUD 的有 {d.flip_5.sum()} 组。',color=red,fontsize=10)
    fig.text(.565,.100,f'种子 103 下，同一操作的收益从 {eg.gain_off:+.2f} 变为 {eg.gain_on:+.2f} AUD。',color=ink,fontsize=10)
    fig.text(.05,.042,'四个窗口 × 五个种子 × 四个目标中心。这里只比较两套固定经营规则，未搜索全部可行策略。右图选取发生过反转的案例。',fontsize=10,color=gray)
    fig.savefig(root/'overview.png',dpi=155)
    plt.close(fig)
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('root',type=Path)
    main(p.parse_args().root)
