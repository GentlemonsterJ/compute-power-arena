"""Human-readable exports from audited raw files. Run after analysis.py and arms B/C."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import hashlib,json
import pandas as pd
import numpy as np
from openpyxl import load_workbook
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter
from analysis import rows,METHODS
from run import HERE,OUT,folder,CFG,write_json
from meter import plot

examples=[('kestrel',168),('alibaba',336)]
labels=dict(dataset="数据集",hours="到达窗口 h",seed="种子",case="实验组",profit="平均利润 AUD",cost="单位交付成本",wins="成交数",
            asked="询价数",coverage="按时卡时 %",sla_pct="违约订单 %",on_time_pct="按时订单 %",dc="中心",
            utilization="GPU 利用率 %",energy="电量 MWh",peak="峰值 MW",electricity="电费 AUD",fines="罚金 AUD",
            outsourcing_pct="外包 %",price_feedback_mae="平均节点价差",line_congestion_pct="拥塞 %",profit_dc="经营利润 AUD",
            registered="报名数",bids="报价数",sold="承接收入",bought="外包支出",transfer="传输成本",
            customer="客户收入",auction="询价成本",improvement="利润变化",diff_site="执行方变化",diff_start="启动时间变化",
            low="95% 下界",high="95% 上界",adaptive_minus_other="贝叶斯组减对照",metric="指标",vs="对照组",
            n="重复数",sd="配对标准差")
names=dict(adaptive="历史预测 + 反事实 + 贝叶斯",history="历史预测 + 反事实",fixed_belief="固定预测 + 反事实",
           markup="固定加价 25%",cost="按成本报价",ewa="EWA 卖方适配",no_opponent="移除对手报价",
           no_cf="无反事实选价",no_trade="只本地",opf="纯 OPF",no_grid_feedback="只回放 NSW1",flat="恒定 75",
           p2p_inspired="P2P-CSM Inspired")


def export_example(item):
    ds,w=item
    p=folder((ds,w,101,'adaptive'))
    path=OUT/'examples'/ds
    path.mkdir(exist_ok=True,parents=True)
    with np.load(p/'grid.npz') as h:
        plot(h,path)
        for k in ('node_price','load','flow','price','mw','busy','gen','angle','lmp','lmp0'):
            x=h[k]
            pd.DataFrame(x,columns=[str(i+1) for i in range(x.shape[1])]).to_csv(path/(k+'.csv'),index_label="hour")
    trial=json.loads((p/'order_trace.json').read_text())
    for k in range(4):
        r=trial["round"]
        owner=r["owner"]==k
        result=dict(id=r["id"],dc=k,role="owner" if owner else "seller",
                    input_at_decision=trial["owner_before"] if owner else trial["private_views"][str(k)],
                    job=trial["owner_contract"] if owner else trial["request"],
                    initial_action=r["owner_action"] if owner else ("Bid" if k in r["participants"] else "Pass"),
                    at_registration_close=r["participants"],after_auction=r["public"])
        if owner:
            result["after_quote_deadline"]=r["bids"]
            result["costs"]={key:r[key] for key in ["now","later","fallback","ask_expected","p_success","reservation"]}
        else:
            result["own_quote"]=next((b for b in r["bids"] if b["bidder"]==k),None)
            result["own_forecast_and_update"]=r["decisions"].get(str(k))
        write_json(path/f"DC{k+1}.json",result)
    jobs=pd.read_parquet(p/"jobs.parquet")
    jobs.to_csv(path/'jobs.csv',index=False)
    events=list(rows(p))
    announcements=[x["public"] for x in events if 'public' in x]
    pd.DataFrame(announcements).to_csv(path/'public.csv',index=False)
    # Summarize privately scored alternative actions for the first deal.
    action_rows=[]
    for k,q in trial["round"]["decisions"].items():
        for n,x in enumerate(q["candidates"]):
            action_rows.append(dict(seller=int(k)+1,chosen=n==q["index"],**x))
    pd.DataFrame(action_rows).to_csv(path/'first_candidates.csv',index=False)


def book(s,c):
    a=s[~s.case.str.startswith("rotate")]
    fields="profit wins asked coverage on_time_pct cost utilization sla_pct peak electricity line_congestion_pct price_feedback_mae".split()
    group=a.groupby(["dataset","hours","case"])[fields].agg(['mean','std'])
    group.columns=[labels[k]+(' · 均值' if op=="mean" else ' · SD') for k,op in group.columns]
    group=group.reset_index()
    c=c.copy()
    c['dc']="DC"+(c.dc+1).astype(str)
    c=c.rename(columns={'profit':'profit_dc'})
    cc=c[c.case=="adaptive"].groupby(["dataset","hours","dc"])[
         "profit_dc customer sold bought electricity transfer fines auction registered bids wins on_time_pct coverage".split()].mean().reset_index()
    ev=pd.read_csv(OUT/'rotation.csv')
    ev['dc']="DC"+(ev.dc+1).astype(str)
    ev=ev.rename(columns={'profit':'profit_dc'})
    brief=pd.DataFrame({"阅读顺序":["场景","窗口","报价对照","电价对照","调度与交易","账本","信息边界","单位","复验"],
         "口径":["四中心。Kestrel 首周和 Alibaba 前两周分别运行。另保留 Alibaba 首周，不合并统计。",
         "额外 48 小时清尾，无新订单。主组种子 101 至 105。两套金额不宜跨窗口直接比较。",
         "前八种竞价策略只替换卖方。贝叶斯组使用统计预测。没有接入大模型。",
         "纯 OPF、只回放 NSW1、恒定 75 与仅本地是机制对照。各组物理潮流仍做约束校核。",
         "B 为无交易下的固定执行地点。C 仅种子 101。两篇原方法的复用边界见 B.md 和 C.md。",
         "利润按每中心每窗口计算。系统电费为四中心合计。按时卡时为全部到达任务基准卡时中按时交付的比例。",
         "离线预测误差可读未公开报价。在线更新只读公告与自身反馈。数值缺失或分母为零记 NA。",
         "单价 AUD/GPU·h。电价 AUD/MWh。能量 MWh。百分数按 0 至 100 计。时间为窗口内小时。",
         "精确验收及带有原始 ID 的日志见 outputs 目录。主表内配对区间为五种子的双侧 t 区间。"]})
    checks=pd.DataFrame(json.loads((OUT/'exact/checks.json').read_text()))
    for k in checks:checks[k]=checks[k].map(lambda x:json.dumps(x,ensure_ascii=False) if isinstance(x,(dict,list)) else x)
    sheets={'读我':brief,'Kestrel':group[group.dataset=="kestrel"],'Alibaba':group[group.dataset=="alibaba"],
            '各中心自适应组':cc,'配对差与区间':pd.read_csv(OUT/'paired.csv'),
            '执行与报价变化':pd.read_csv(OUT/'matched_plans.csv'),
            '轮换竞争':ev[['dataset','dc','seed','profit_dc','profit_all_markup','improvement','bids','wins','sold','bought']],
            '调度对照 B':pd.read_csv(OUT/'B'/'paired_delta.csv'),'交易对照 C':pd.read_csv(OUT/'C'/'summary.csv'),
            '单次撤回干预':pd.read_csv(OUT/'cf'/'paired.csv'),'手算验收':checks,
            '逐场汇总':s.drop(columns=['order_hash']),'逐中心明细':c}
    out=HERE/"results.xlsx"
    with pd.ExcelWriter(out,engine="openpyxl") as writer:
        for name,table in sheets.items():
            report=table.copy()
            for k in ('case','vs'):
                if k in report:report[k]=report[k].replace(names)
            report=report.rename(columns=labels)
            report.to_excel(writer,sheet_name=name,index=False,na_rep="NA")
            ws=writer.sheets[name]; ws.freeze_panes='D2' if name!="读我" else 'A2'
            ws.auto_filter.ref=ws.dimensions
            ws.sheet_view.showGridLines=False
            ws.row_dimensions[1].height=33
            for i,column in enumerate(ws.columns,1):
                width=max([14,len(str(column[0].value))*1.5]+[len(z.value)*1.65+2 for z in column[1:] if isinstance(z.value,str)])
                ws.column_dimensions[get_column_letter(i)].width=min(115 if name=="读我" else 44,width)
                for cell in column:
                    head=cell.row==1
                    cell.fill=PatternFill("solid",fgColor="143850" if head else ("E8F6F2" if cell.row%2==0 else "FDFDFD"))
                    cell.font=Font(name="Microsoft YaHei",color="FFFFFF" if head else "173850",size=10,bold=head)
                    cell.alignment=Alignment(vertical="center",wrap_text=head or name in ("手算验收","读我"))
                    if isinstance(cell.value,float):cell.number_format='#,##0.00000;[Red]-#,##0.00000;0.00000'
                    if name in ("手算验收","读我"):ws.row_dimensions[cell.row].height=32
    wb=load_workbook(out,read_only=True)
    for key,table in sheets.items():assert wb[key].max_row==len(table)+1
    wb.close()


def institution():
    p=HERE/'C.md'
    text=p.read_text().split("## 实际运行结果")[0]
    x=pd.read_csv(OUT/'C/summary.csv')
    lines=["## 实际运行结果","","一次种子 101 的独立重跑。利润是每中心每窗口的 AUD。购电为四中心合计。不同窗口不直接比较金额。",
           "","|轨迹|制度|询价|成交|付费|利润|按时订单 %|按时卡时 %|购电|","|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in x.itertuples():
        q=(OUT/'C'/f'{r.dataset}_{r.hours}h'/'101' if r.case=="p2p_inspired"
           else folder((r.dataset,r.hours,101,r.case)))
        j=pd.read_parquet(q/'jobs.parquet')
        lines.append(f'|{r.dataset}|{names[r.case]}|{r.asked}|{r.wins}|{(j.service>0).sum()}|{r.profit:.2f}|{r.on_time_pct:.2f}|{r.coverage:.2f}|{r.electricity:.2f}|')
    lines.append("")
    for r in x[x.case=="p2p_inspired"].itertuples():
        lines.append(f'- {r.dataset} 有 {r.negotiations:.0f} 轮对偶协商，{r.failed_negotiations:.0f} 轮未收敛。{r.alternatives:.0f} 条候选边中，{r.partial:.0f} 条未能匹配整单，{r.agreements:.0f} 份合格协议中选中 {r.wins} 份。')
    lines.append("- 一次运行足以核验交易款与实际交付，仍不足以判断制度优劣。")
    p.write_text(text+"\n".join(lines)+"\n")


def run():
    s=pd.read_csv(OUT/'runs.csv');c=pd.read_csv(OUT/'centers.csv')
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(export_example,examples))
    book(s,c)
    institution()
    digest=OUT/'manifest.sha256'
    files=[*HERE.glob("*.py"),*HERE.glob("*.json"),HERE/"run.sh",*OUT.glob('*.csv'),*OUT.glob('runs/*/*/*/jobs.parquet'),
           *[HERE.parent/'src'/f for f in ['grid.py','p2p.py','ndane.py']],
           HERE.parent/'configs/model.json',HERE.parent/'inputs/aemo.csv',HERE/'results.xlsx']
    digest.write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(HERE.parent)}\n"
                              for p in sorted(files)))
    print("Exported",len(s),"audited runs and",len(c),"center records")

if __name__=='__main__':run()
