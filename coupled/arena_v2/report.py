"""Rebuild the Chinese review and companion spreadsheet from checked outputs."""
from pathlib import Path
import pandas as pd
import numpy as np
from engine import ROOT, DESIGN
def load(path):return pd.read_csv(ROOT/(path+'.csv'))
def table(frame):
    def val(x):
        if pd.isna(x):return 'NA'
        return f'{x:.2f}' if isinstance(x,float) else str(x)
    return '\n'.join(['| '+' | '.join(frame.columns)+' |','|'+'---|'*len(frame.columns)]+['| '+' | '.join(map(val,r))+' |' for r in frame.itertuples(index=False,name=None)])
def display(data,keys,columns):
    small=data[data.arm.isin(keys)][list(columns)].copy()
    small['arm']=pd.Categorical(small.arm,keys,ordered=True)
    small=small.sort_values(['dataset','arm'],ascending=[False,True])
    return small.rename(columns=columns)
def write():
    means=load('summary/means')
    runs=load('summary/runs')
    quality=load('checks/joint_means')
    assert len(runs)==560 and len(load('extension/physical'))==80
    assert runs.active_utilization.between(0,100).all()
    for item in ('checks/physical','checks/loss','checks/joint_runs'):
        assert len(load(item))==len(runs)
    x=means.merge(quality[['arm','dataset','meeting','joint','joint_ontime','opportunity_hours']],on=['arm','dataset'],validate='1:1')
    keys=['v26base','v26','v26off','v26warm']
    week=display(x,keys,dict(dataset='数据',arm='组别',trade_multi_n='多报价',ten_n='竞争',meeting='两份合格',joint='两条件兼具',joint_ontime='兼具且按时',trade_deal_n='全部成交',trade_ontime_n='外包按时',centers_switching='跨时切换中心数'))
    economics=display(x,keys,dict(dataset='数据',arm='组别',active_utilization='利用率 %',ontime_pct='按时订单 %',ontime_work_pct='按时卡时 %',profit='单中心利润',unit_delivery_cost='交付成本',electricity='电费',sla_penalty='罚金'))
    loss=display(load('checks/loss_means'),['v26base','v26'],dict(dataset='数据',arm='组别',impossible_work_pct='零等待也逾期',feasible_unstarted_work_pct='可按时但未启动',feasible_failed_work_pct='启动后失败',feasible_late_work_pct='交付迟到',ontime_work_pct='按时'))
    ar=load('summary/paired')
    ax=load('checks/joint_pairs')
    pairs=pd.concat([ar,ax[ax.metric=='joint']])
    pairs=pairs[(pairs.arm=='v26')&(pairs.ref=='v26base')]
    mapping={'trade_multi_n':'多报价单','ten_n':'竞争单','joint':'兼具两条件','trade_deal_n':'成交','trade_ontime_n':'按时外包','ontime_work_pct':'按时卡时百分点','centers_switching':'切换中心数','profit':'单中心利润 AUD'}
    pairtab=pd.DataFrame({'指标':list(mapping.values())})
    for d in ['kestrel','alibaba']:
        q=pairs[pairs.dataset==d].set_index('metric')
        pairtab[d]=[f'{q.loc[k,"mean"]:+.2f} [{q.loc[k,"lo"]:.2f}, {q.loc[k,"hi"]:.2f}]' for k in mapping]
    supplemental=display(load('extension/fortnight_means'),['d14old','d14'],dict(dataset='数据',arm='组别',jobs='到达数',trade_multi_n='多报价',ten_n='竞争单',ontime_work_pct='按时卡时 %',active_utilization='利用率 %',profit='单中心利润'))
    rival=display(load('rival/orders_by_arm'),['v26base','v26'],dict(dataset='数据',arm='组别',multi_orders='多报价订单',actual_winner_flip='可改变中标者',best_flip='最佳动作变化',bid_to_bid='最优非空报价变化',loss_gt_ten='沿用原选择损失超 0.10'))
    a=load('summary/center_means')
    center=display(a,['v26'],dict(dataset='数据',arm='组别',dc='中心',incoming='承接',outgoing='委托',revenue='客户收入',sold='服务收入',bought='委托支付',energy_cost='电费',fines='罚金',transfer='传输',inquiry='询价',profit='利润'))
    doc=(ROOT/'review_template.md').read_text()
    for key,value in [('week',week),('economics',economics),('loss',loss),('pairtab',pairtab),('supplemental',supplemental),('rival',rival),('center',center)]:
        doc=doc.replace('@@'+key+'@@',table(value))
    blocks=[]
    for stage in range(6):
        tags=[k for k,c in DESIGN['arms'].items() if c['stage']==stage]
        short=display(x,tags,dict(dataset='数据',arm='组别',trade_call_n='询价',trade_multi_n='多报价',ten_n='竞争',joint='兼具',trade_deal_n='成交',trade_ontime_n='按时外包',ontime_work_pct='按时卡时 %',profit='单中心利润'))
        blocks.append('### V2.'+str(stage)+'\n\n'+'。'.join(f"{tag} {DESIGN['arms'][tag]['desc']}" for tag in tags)+'。\n\n'+table(short))
    (ROOT/'REPORT.md').write_text(doc.replace('@@short@@','\n\n'.join(blocks)))
    tabs={'七天竞争':week,'七天履约和经济':economics,'七天差值与95%区间':pairtab,'违约卡时构成':loss,'逐中心':center,'对手上下调价':rival,'十四天':supplemental}
    for name,file in [('交付上界','checks/capacity_bounds'),('逐种子供给上界','checks/intervals'),('逐时订单','checks/arrival_hours'),('联合条件均值','checks/joint_means'),('联合条件配对','checks/joint_pairs'),('联合逐单','checks/joint_jobs'),('原交期复评','extension/sla_means'),('扩展估时','extension/extra_means'),('补充配对','extension/paired'),('电价单步','direct/summary'),('同名单报价','direct/overlap'),('电价单步区间','direct/seed_ci'),('对手报价','rival/orders_by_arm'),('对手分档','rival/by_step'),('合同与结算','checks/loss_means'),('按窗口归因','checks/loss_by_window'),('物理核验','checks/physical'),('校准与盲测','calibration/evaluation')]:
        tabs[name]=load(file)
    with pd.ExcelWriter(ROOT/'summary/diagnostics.xlsx',engine='xlsxwriter') as out:
        header=out.book.add_format({'bg_color':'#143454','font_color':'white','bold':True,'valign':'vcenter'})
        fmt=out.book.add_format({'num_format':'0.00##'})
        for title,df in tabs.items():
            df.to_excel(out,sheet_name=title,index=False,na_rep='NA')
            ws=out.sheets[title];ws.freeze_panes(1,2);ws.set_row(0,28)
            ws.autofilter(0,0,len(df),len(df.columns)-1)
            for k,col in enumerate(df):
                ws.write(0,k,col,header)
                ws.set_column(k,k,34 if '区间' in title else max(15,min(34,len(col.encode())+4)),fmt if df[col].dtype.kind=='f' else None)
    from html_view import publish
    publish(ROOT)
if __name__=='__main__':write()
