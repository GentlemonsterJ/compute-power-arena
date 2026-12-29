"""Offline hourly replay, based exclusively on the two audited CSV files.
Run python benchmark_v2/dashboard.py. Requires only the Python standard library.
"""
import base64
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_cases(path, site=False):
    """Keep raw strings in the payload so downloads retain original decimal values."""
    cases = defaultdict(dict)
    cols = None
    files = [path]
    if not path.exists() and path.parent == ROOT/'results':
        files = sorted((ROOT/'runs').glob('*/*/*/'+path.name))
        if not files:
            raise FileNotFoundError(path)
    for path in files:
        with path.open(encoding="utf-8-sig", newline="") as fp:
            data = csv.reader(fp)
            header = next(data)
            if cols is not None and cols != header:
                raise ValueError(f"Inconsistent headers in {path}")
            cols = header
            if len(cols) != len(set(cols)):
                raise ValueError(f"Duplicate column in {path}")
            for n, row in enumerate(data, 2):
                if len(row) != len(cols):
                    raise ValueError(f"{path}:{n} has incorrect row length")
                r = dict(zip(cols, row))
                key = (r['dataset'], int(r['offset']), int(r['seed']))
                index = (r['method'], int(r['round']), int(r['dc']) if site else 0)
                if index in cases[key]:
                    raise ValueError(f"Duplicate round {key=} {index=}")
                cases[key][index] = row
    return cols, cases


def pack(runs):
    rhead, rounds = read_cases(runs/'rounds.csv')
    chead, centers = read_cases(runs/'centers.csv', True)
    if not rounds or rounds.keys() != centers.keys():
        raise ValueError("Inconsistent center and market scopes")
    meta = []
    for key, records in sorted(rounds.items()):
        sites = centers[key]
        methods = sorted({i[0] for i in records})
        count = max(i[1] for i in records)
        ref = [records[methods[0], t, 0][rhead.index("phase")] for t in range(1, count+1)]
        active = ref.count("test")
        if not active or ref != ['test']*active + ['tail']*(count-active):
            raise ValueError(f"Invalid test and tail labels for {key}")
        if len(records) != count*len(methods) or len(sites) != 4*len(records):
            raise ValueError(f"Incomplete rounds for {key}")
        for m in methods:
            for t in range(1, count + 1):
                if records[m,t,0][rhead.index('phase')] != ref[t-1] or any(
                        sites[m,t,dc][chead.index('phase')] != ref[t-1] for dc in range(1,5)):
                    raise ValueError(f"Differing phases for {key}/{m}/{t}")
        obj = [[records[k] for k in sorted(records)], [sites[k] for k in sorted(sites)]]
        raw = json.dumps(obj, ensure_ascii=False, separators=(',',':'), allow_nan=False).encode('utf8')
        data = base64.b64encode(gzip.compress(raw, compresslevel=6, mtime=0)).decode('ascii')
        meta.append(dict(dataset=key[0], offset=key[1], seed=key[2], methods=methods,
                         active=active, count=count, packed=data))
    return dict(headers=[rhead,chead], cases=meta)


PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>D 组 · 算电市场逐轮回放</title>
<style>
:root{--ink:#1b344b;--muted:#516b80;--line:#dde6ec;--sub:#f3f7f9;--blue:#2056b3;--sea:#007769;--hot:#ab550f;--white:#fff}
*{box-sizing:border-box}
body{margin:0;background:#f1f5f8;color:var(--ink);font:14px/1.55 "Inter","Segoe UI","PingFang SC","Microsoft YaHei","Noto Sans SC",Arial,sans-serif;font-variant-numeric:tabular-nums}
h1,h2,h3,p{margin:0} h1{font-size:24px;line-height:1.33;font-weight:700;letter-spacing:.03em}
h2{font-size:17px;font-weight:700} h3{font-size:15px;font-weight:650}
.wrap{max-width:1480px;margin:0 auto;padding:0 3.1%}
.top{background:#122d43;color:white;border-top:4px solid #24aaa1}
.header,.title,.row,.seg,.controls,.fields,.legend,.switch,.brand{display:flex;align-items:center}
.row,.title,.header{justify-content:space-between;gap:12px}
.header{padding:19px 0}.brand{gap:14px}.brand svg{width:50px}
.header p,.header a{color:#c4dae6;font-size:13px;margin-top:4px}
.tag{padding:3px 9px;border-radius:5px;font-size:12px;line-height:1.45;font-weight:650;display:inline-block;color:#236053;background:#e0f5ef}
.tag.tail{color:#844900;background:#fff0d9}
button,input,select{color:inherit;font:inherit;letter-spacing:0;accent-color:var(--blue)}
button,select{cursor:pointer;border:1px solid #c8d6df;background:#fff;border-radius:7px;min-height:34px;padding:5px 11px;white-space:nowrap}
button:focus-visible,select:focus-visible,input:focus-visible,summary:focus-visible{outline:3px solid #38a7e5;outline-offset:1px}
button:disabled{cursor:default;opacity:.44}
button:not(:disabled):hover{background:#e6f0f7;color:#153454}
button[aria-pressed=true]{background:#e5effe;border-color:#82a9e5;color:#1d519c;font-weight:650}
.primary{background:#1b4871;color:white;border:1px solid #3275a2}
.header button{background:#24465e;color:#fff;border-color:#48718b;padding:6px 13px}
.header button:hover{color:#fff;background:#305673}
button svg{height:16px;width:16px;vertical-align:-3px;margin-right:6px}
#hint{padding:50px 3%;text-align:center}#ui[hidden],*[hidden]{display:none!important}
section,.box{border:1px solid var(--line);border-radius:13px;background:white;margin-top:15px;padding:18px 21px;box-shadow:0 2px 4px #18334605;min-width:0}
section>p,.tiny,.sub,.hint{font-size:13px;color:var(--muted);line-height:1.62}
.fields{gap:13px 24px;flex-wrap:wrap;padding:15px 21px}
.fields label{display:flex;align-items:center;gap:8px}
.dim{font-size:13px;color:#577181;font-weight:500}
.seg {gap:0;flex-wrap:nowrap}
.seg button{border-radius:0;margin-left:-1px}
.seg button:first-child{border-radius:7px 0 0 7px;margin-left:0}
.seg button:last-child{border-radius:0 7px 7px 0}
.seg button[aria-pressed=true]{z-index:1}
.switch{gap:9px}.switch label{display:inline-flex;gap:4px;cursor:pointer}
input[type=checkbox]{width:15px;height:15px;cursor:pointer;margin:0}
.legend{gap:8px 18px;flex-wrap:wrap;font-size:13px}
.legend label{cursor:pointer;display:inline-flex;align-items:center;gap:6px}
.legend b{color:var(--ink);font-size:14px}
.metrics{margin-top:14px;display:flex;gap:7px;flex-wrap:wrap}
.metrics button{border:none;background:var(--sub);min-height:31px;font-size:13px;padding:4px 10px}
.metrics button[aria-pressed=true]{background:#214867;color:white}
.metrics select{font-size:13px;min-height:30px;padding:2px 7px;max-width:190px}
#seriesHeading{display:flex;justify-content:space-between;align-items:center;gap:6px 18px;flex-wrap:wrap;margin:14px 0 3px;font-size:14px}
#seriesValue{display:flex;gap:10px 19px;align-items:center;flex-wrap:wrap;text-align:right}
#seriesValue span{font-weight:650}
#seriesValue b{font-size:17px;margin-left:4px}
.axis{font-size:12px;fill:#547087}
.chart{position:relative;min-width:0;cursor:crosshair;touch-action:pan-y}
.chart svg{display:block;width:100%;overflow:visible}
.tip{position:absolute;pointer-events:none;display:none;z-index:9;background:#122b42f5;color:white;border-radius:7px;padding:10px 13px;box-shadow:0 3px 9px #0002;font-size:13px;line-height:1.7;min-width:150px;white-space:nowrap}
.tip i,.dot{display:inline-block;width:9px;height:9px;margin-right:6px;border-radius:50%;background:var(--tone)}
.tip strong{float:right;padding-left:13px}
.controls{border-top:1px solid var(--line);padding-top:13px;gap:10px;flex-wrap:wrap}
.controls input[type=range]{flex:1;margin:0 3px;min-width:100px;cursor:pointer}
.controls input[type=number]{border:1px solid #c8d7e2;background:#fcfdfe;border-radius:7px;width:71px;padding:5px 2px 5px 7px;color:#173e62;font-weight:700}
.controls b{font-size:13px}
#when{min-width:142px;font-size:13px}
.lineup{display:grid;grid-template-columns:minmax(0,1.95fr) minmax(365px,1fr);gap:15px;align-items:stretch}
.twin{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:15px}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin-top:14px}
.kpi{background:var(--sub);padding:13px;border-radius:9px}
.smallcaps{font-size:12px;color:var(--muted)}
table{border-collapse:collapse;white-space:nowrap;text-align:right;width:100%;font-size:13px}
th,td{padding:8px 10px;border-bottom:1px solid #e5edf1}
th{color:#4e677b;background:var(--sub);font-weight:600}
td:first-child,th:first-child{text-align:left}
tr:last-child td{border-bottom:none}
td.warn{color:#b84527;font-weight:650}
.scroll{overflow-x:auto;scrollbar-color:#ccdce3 transparent}
#roundTable{margin:10px 0 5px}#roundTable th,#roundTable td{padding:5px 6px;line-height:1.58}
#roundTable td:first-child{color:#466277}
#roundTable td:not(:first-child){font-weight:620}
#roundTable tr.priority td{background:#f1f7f9;font-weight:700}
#roundTable th{background:none;padding-top:0}
.title{flex-wrap:wrap}.blockTitle{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
#missNote{margin-top:9px;font-size:12px;line-height:1.5}
.datasetTag{font-size:12px;background:#e9f0f4;padding:4px 8px;border-radius:6px;color:#35546d}
#dcBars,#trade{margin-top:7px}
#dcBars svg,#trade svg{display:block;width:100%;overflow:visible}
#ledger{margin-top:14px}
#ledger th:first-child,#ledger td:first-child{position:sticky;left:0;z-index:2;background:#f7f9fa}
#ledger td{background:white}
#ledger .last td{border-bottom:1.5px solid #b6cad7}
#ledger td:nth-child(2){font-weight:650}
#ledger tr:hover td{background:#eef6fb}
#ledger td button{padding:0;min-height:25px;border:none;background:transparent;font-weight:650;color:#246299}
#ledger td button:hover{text-decoration:underline}
#ledger tr.focus td{background:#f3f8fe}
#ledger td:first-child{min-width:54px}
#actions{margin-top:11px;padding:10px 12px;background:var(--sub);border-radius:8px;color:var(--muted);font-size:13px}
#actions button{padding:2px 8px;min-height:26px;color:#205273;font-size:12px}#actions button:disabled{color:var(--muted);opacity:1}
#actions .row{gap:6px;justify-content:flex-start;flex-wrap:wrap}
#actions .row+div{margin-top:6px}
.foot{margin:14px 0 34px;color:var(--muted);font-size:13px;line-height:1.75}
details{background:white;border:1px solid var(--line);border-radius:10px;margin:15px 0;padding:13px 20px}
details summary{cursor:pointer;font-weight:650;font-size:15px}
details p{margin-top:9px;color:#3e586f}
details b{color:#173e58}
@media(max-width:1170px){.wrap{padding:0 2%}.lineup{grid-template-columns:minmax(0,1.68fr) minmax(325px,1fr)}section,.box{padding:15px}.fields{gap:10px 16px}.header{padding:15px 0}.fields .legend{margin-right:auto}.fields .dim{font-size:12px}.lineup .chart{margin-top:7px}#roundTable{font-size:12px}}
@media(max-width:930px){.lineup,.twin{grid-template-columns:minmax(0,1fr);gap:0}#roundTable{font-size:14px}.wrap{padding:0 3.5%}.header h1{font-size:21px}.brand svg{display:none}#headText{font-size:12px}.header a{display:none}}
@media(max-width:620px){section,.box{padding:14px 13px;margin-top:10px}.wrap{padding:0 10px}.header{display:block}.header .row{margin-top:9px;justify-content:flex-start}h1{font-size:19px}.title h2{font-size:16px}.title{gap:7px}.fields{gap:9px}.fields select{font-size:13px}.legend{gap:6px 12px;font-size:12px}.legend label{gap:4px}.controls{gap:7px}.controls input[type=range]{order:3;flex-basis:100%}.controls button{padding:4px 7px}.controls #when{flex-basis:100%}.metrics button{font-size:12px}.metrics{gap:5px;margin-top:9px}#seriesValue b{font-size:15px}#roundTable{font-size:12px}#seriesValue{gap:5px 15px;font-size:12px}.sub,.hint,.tiny{font-size:12px}.fields .dim{font-size:12px}.dim{font-size:12px}.row{gap:7px}.fields label{gap:4px}#ledger tr th,#ledger tr td{font-size:12px}#roundTable td,#roundTable th{padding:5px 3px}.seg button{font-size:13px}.header .row{gap:8px}.header button{font-size:13px}.chart{overflow:hidden}#scope{max-width:152px}}
@media print{body{background:#fff}.wrap{max-width:none;margin:0;padding:0}.header{color:#173e58}.header p{color:#32536a}.top{background:#fff}section,.box{box-shadow:none;break-inside:avoid}.controls,.tip,.header .row,.foot{display:none!important}.lineup,.twin{grid-template-columns:1fr}*{print-color-adjust:exact}}
</style>
</head>
<body>
<div class="top"><div class="wrap"><div class="header">
 <div class="brand">
  <svg viewBox="0 0 48 48" aria-hidden="true" fill="none" stroke-linecap="round" stroke-width="2.5">
   <rect x="1" y="1" width="46" height="46" rx="11" fill="#1a435c"/><path stroke="#64d9c5" d="M9 34V19 M19 34V12 M29 34V25 M39 34V18"/><path d="M8 29L18 21L28 24L39 11" stroke="#e9fcff"/>
  </svg>
  <div><h1>算电市场逐轮回放</h1><p id="headText">D 组　·　单卡任务保留 5 分钟至 24 小时，周内打散到达时刻</p></div>
 </div>
 <div class="row"><a href="#definitions">统计口径</a><button id="exportRuns" title="当前数据集、窗口、种子和选中方法的逐轮原始数据">导出逐轮 CSV</button><button id="exportSites" title="含四个中心的各轮原始数据">导出中心 CSV</button></div>
</div></div></div>
<div class="wrap">
<div id="hint">正在读取本地实验数据…</div>
<noscript>请启用浏览器 JavaScript 以查看本地数据。</noscript>
<main id="ui" hidden>
<div class="box fields">
 <div id="dataset" class="seg" aria-label="数据集"></div>
 <label><span class="dim">测试窗口</span><select id="window"></select></label>
 <label><span class="dim">种子</span><select id="seed"></select></label>
 <div class="legend" id="methods" aria-label="比较方法"></div>
 <label class="switch"><input id="tail" type="checkbox"><span id="tailText">含清尾</span></label>
</div>
<div class="lineup">
<section>
 <div class="title"><h2>逐轮走势</h2><div class="switch"><label id="deltaCheck" title="显示第二条减第一条，仅两种方法时可选"><input type="checkbox" id="delta">画差值</label><select id="scope" aria-label="折线图统计范围"><option value="0">全市场</option><option value="1">DC1</option><option value="2">DC2</option><option value="3">DC3</option><option value="4">DC4</option></select><button id="svg" title="保存当前折线图和图例，格式为 SVG">保存图表</button></div></div>
 <div id="metrics" class="metrics"></div>
 <div id="seriesHeading"><span id="seriesUnit"></span><div id="seriesValue"></div></div>
 <div id="chart" class="chart"><svg id="lines" role="img" aria-label="按轮次展示所选指标"></svg><div class="tip"></div></div>
 <div class="controls">
  <button id="play" class="primary" aria-label="播放或暂停逐轮回放">▶ 播放</button><button id="prev" aria-label="上一轮">‹</button>
  <label>第 <input type="number" id="step" min="1" aria-label="轮次或小时序号"> <span id="stepUnit">轮</span></label><button id="next" aria-label="下一轮">›</button>
  <input type="range" id="scrub" min="1" aria-label="滑动选择轮次"><span id="when"></span>
 </div>
 <div class="tiny" id="hintLine">点击曲线切换轮次，也可拖动滑块或使用左右方向键。勾选“画差值”可放大两条轨迹的差异。</div>
 <div id="actions"></div>
</section>
<section>
 <div class="title"><h2 id="snapTitle">本轮市场</h2><span class="tag" id="phase"></span></div>
 <div class="scroll"><table id="roundTable"></table></div>
 <div class="tiny" id="missNote"></div>
</section>
</div>
<div class="twin">
<section>
 <div class="title"><h2 id="dcTitle">四中心对照</h2><select id="barMetric" aria-label="中心指标"></select></div>
 <div class="sub" id="barLegend"></div><div id="dcBars"></div>
</section>
<section>
 <div class="title"><h2 id="tradeTitle">交易与负荷</h2><select id="miniMetric" aria-label="小图指标"></select></div>
 <div class="sub" id="miniHelp"></div>
 <div id="trade" class="chart"><svg id="mini" role="img" aria-label="本轮交易或电网指标"></svg><div class="tip"></div></div>
</section>
</div>
<section>
 <div class="title"><h2 id="ledgerTitle">各中心账本</h2><div id="ledgerTabs" class="seg"></div></div>
 <p class="tiny" id="ledgerSub"></p>
 <div class="scroll"><table id="ledger"></table></div>
</section>
<details id="definitions"><summary>指标定义与比较范围</summary>
 <p><b>时间。</b> 每轮是 1 小时的实际执行，电网每 15 分钟计量。各次决策向前规划 24 小时，只落实第一小时。跨轮保留队列、在运行任务和已承诺资源。求解器内部迭代不推动时钟。窗口偏移按原实验记录的小时数标记。图中第 1 天从该窗口起点算起。</p>
 <p><b>读取一条回放。</b> 选择数据集、窗口和随机种子。各条曲线都对应同一个种子，未跨窗口或跨种子求平均。不同方法的订单与资源起点相同，后续队列由各方法分别推进。初始 24 小时预热不展示。可勾选清尾查看最后一单之后的执行和费用。清尾时只处理存量任务，没有新的博弈。上方图横坐标为每小时序号。清尾序号延续，不计入求解次数。</p>
 <p><b>方法。</b> NDANE 通过中心顺序最佳响应和网络惩罚调整本地负荷，不允许跨中心买卖。P2P-CSM 允许双边交易和电价反馈。P2P-Local 为关闭交易的本地调度对照。仅比较 NDANE 与 P2P-Local 时，两种方法都无交易权限。不同权限下的差异可能来自交易机制。</p>
 <p><b>交易。</b> 计划委托量取当轮计划首小时。分配量按整单预计时长计，交易笔数按新委托的订单数计。承接收入与委托费在交付结算时按锁定单价乘计费卡时入账，迟交仍付，终止不付。成交时间与收入确认时间可能不同。清尾期不新增交易，存量订单仍可结算。</p>
 <p><b>账本。</b> 客户收入到达时确认，迟交或终止罚金在结算时确认。本地收入与承接收入之和，扣除委托支出、电费、外部传输和履约罚金，得到各中心经营利润。全市场累计利润按四家加总，交易款在买卖双方抵消。结算窗口中的基础用电和仍在运行任务的用电均计费。AUD 为澳元，GPU·h 为卡时。</p>
 <p><b>电网。</b> 系统峰值包含背景负荷，中心峰值只含四家用电。市场电价是四家小时均价。中心间电价差是四个 15 分钟时段价差的均值，每个时段取最高中心电价减最低中心电价。最大线路负载率按启用备用供电后的潮流计算。图表无值时显示长横线，0 表示有记录且数值为零。不同求解器的迭代次数含义不同。NDANE 内层以顺序最佳响应计，P2P-CSM 内层以 ADMM 迭代计，P2P-Local 不启用交易求解。</p>
 <p><b>导出。</b> 两个 CSV 按当前数据集、窗口、种子、方法与清尾开关筛选。逐轮表覆盖全市场，中心表保留全部四家。文件沿用实验 CSV 的字段和原始数值。</p>
</details>
<div class="foot" id="footer"></div>
</main>
</div>
<script id="payload" type="application/json">__PAYLOAD__</script>
<script>
'use strict';

const el=id=>document.getElementById(id);
const payload=JSON.parse(el('payload').textContent);
el('payload').remove();
const colors={'NDANE':'#00776a','P2P-CSM':'#2455b3','P2P-Local':'#ab550f'};
const dataName={kestrel:'Kestrel H100',alibaba:'Alibaba A100'};
const metrics={
 cumulative_profit:['累计利润','AUD',2],profit:['当轮利润','AUD',2],
 electricity:['电费','AUD',3],fines:['罚金','AUD',2],revenue:['本地收入','AUD',2],
 sold:['承接收入','AUD',3],bought:['委托支出','AUD',3],transfer:['传输费','AUD',3],
 util_pct:['GPU 利用率','%',2],backlog:['轮初待启动','单',0],running:['轮初运行','单',0],
 arrivals:['新订单','单',0],started:['启动','单',0],completed:['成功交付','单',0],
 ontime:['按时交付','单',0],failed:['终止','单',0],trades:['新交易','单',0],
 busy_h:['GPU 占用','GPU·h',2],price:['节点电价','AUD/MWh',2],
 base_price:['基础电价','AUD/MWh',2],plan_trade_h:['计划委托','GPU·h',3],
 assigned_h:['实际分配（估时）','GPU·h',3],sent:['发出','单',0],received:['接入','单',0],
 plan_buy_h:['计划买入','GPU·h',3],plan_sell_h:['计划卖出','GPU·h',3],
 power_mw:['平均功率','kW',3,1000],dc_peak_mw:['中心总峰值','kW',3,1000],
 peak_mw:['系统峰值','MW',4],max_line_pct:['最大线路负载率','%',2],backup_mwh:['备用供电','kWh',3,1000],
 outer:['外层迭代','次',0],inner:['内层迭代合计','次',0],converged:['收敛','',0],capacity:['GPU 容量','张',0],
 plan_mw:['计划功率','kW',3,1000],decision_price:['决策电价','AUD/MWh',3],
 expected_new_h:['预测新增量','GPU·h',3],expected_booked_h:['预留量','GPU·h',3],
 price_spread:['中心间电价差','AUD/MWh',3],assigned_buy_h:['分配买入','GPU·h',3],assigned_sell_h:['分配卖出','GPU·h',3],
 ref_h:['到达参考量','GPU·h',3],ontime_h:['准时交付量','GPU·h',3],planned_shift_h:['计划移峰量','GPU·h',3],
 deferred:['延期安排','单',0],energy_mwh:['总用电量','kWh',3,1000],plan_line_pct:['计划线路负载率','%',3],
 plan_over_pct:['计划越限率','%',3],pre_backup_max_pct:['备用供电前线路负载率','%',3],actual_over_pct:['实际越限率','%',3],
 cycle:['二周期振荡','次',0],solver_s:['求解耗时','秒',4]
};
const colorsFallback=['#006c66','#2455b3','#ab550f','#744b93'];

const marketFields=['cumulative_profit','profit','util_pct','price','trades','backlog','arrivals','started','running','completed','ontime','failed','busy_h','revenue','electricity','fines','plan_trade_h','assigned_h','base_price','dc_peak_mw','peak_mw','max_line_pct','backup_mwh','outer','inner','ref_h','ontime_h','planned_shift_h','deferred','expected_new_h','expected_booked_h','price_spread','energy_mwh','plan_line_pct','plan_over_pct','pre_backup_max_pct','actual_over_pct','cycle','solver_s','sold','bought','transfer'];
const dcFields=['cumulative_profit','profit','util_pct','price','sent','received','arrivals','started','running','backlog','completed','ontime','failed','busy_h','revenue','electricity','fines','sold','bought','transfer','plan_buy_h','plan_sell_h','power_mw','plan_mw','decision_price','expected_new_h','expected_booked_h','assigned_buy_h','assigned_sell_h','ref_h','ontime_h','deferred','planned_shift_h'];
const custom={
  orders:['capacity','arrivals','backlog','running','started','completed','ontime','failed','sent','received'],
  money:['revenue','sold','bought','transfer','electricity','fines','profit','cumulative_profit'],
  power:['busy_h','util_pct','power_mw','plan_mw','decision_price','price','electricity','plan_buy_h','plan_sell_h']
};
const tabNames={orders:'任务',money:'收入与支出',power:'能源与计划'};
const details={
 orders:'新订单、成功交付、按时交付和终止归原签约中心。运行、待启动和启动归执行中心。发出与接入为当轮新增委托。单位为笔，容量按 GPU 张数计。',
 money:'单位为 AUD。本地收入按订单到达计，交付时确认交易款，交付或终止时扣罚。利润均按各中心独立账本统计。',
 power:'GPU 占用及交易计划用 GPU·h，利用率用 %，计划与真实功率用 kW，决策与实际电价用 AUD/MWh，电费用 AUD。'
};
const groups={
 'trade_plan':['委托计划与分配','首小时计划及实际分配的预计卡时，单位 GPU·h。',['plan_trade_h','assigned_h']],
 'trade_count':['跨中心交易量','每小时新分配的跨中心订单数，单位为笔。',['trades']],
 'price':['节点电价与基价','四中心均价及外部基价，单位 AUD/MWh。',['price','base_price']],
 'peak':['四中心功率峰值','每小时四个 15 分钟时段的最大合计功率，单位 kW。',['dc_peak_mw']],
 'net':['线路负载率','计入备用供电后的当轮最大线路负载率，单位 %。',['max_line_pct']],
 'price_spread':['中心间电价差','逐刻最高和最低电价之差的小时均值。',['price_spread']],
 'before':['备用供电前负载率','备用供电前线路负载率的当轮峰值。',['pre_backup_max_pct']],
 'inner':['内层迭代合计','各自方法内部求解迭代次数之和，清尾无求解。',['inner']],
 'iter':['外层迭代次数','各自算法的外层更新次数，清尾阶段无求解。',['outer']]
};
const escape=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const uniq=a=>Array.from(new Set(a));
const numbers=a=>uniq(a).sort((x,y)=>x-y);
const tone=m=>colors[m]||colorsFallback[Math.max(0,state.all.indexOf(m))%4];
const options=(id,ls,selected)=>{el(id).innerHTML=ls.map(([k,t])=>'<option value="'+escape(k)+'">'+escape(t)+'</option>').join('');if(selected!=null)el(id).value=selected};

const selectBtns=(id,ls,current)=>el(id).innerHTML=ls.map(([k,t])=>'<button data-key="'+escape(k)+'" aria-pressed="'+(k===current)+'">'+escape(t)+'</button>').join('');
const fmts=Array.from({length:7},(_,d)=>new Intl.NumberFormat('zh-CN',{minimumFractionDigits:d,maximumFractionDigits:d}));
const fmt=(a,d=2)=>Number.isFinite(a)?fmts[d].format(Math.abs(a)<.5*Math.pow(10,-d)?0:a):'—';
const number=v=>v==null||/^(?:|nan|na|null|none)$/i.test(String(v))?null:/^true$/i.test(v)?1:/^false$/i.test(v)?0:Number.isFinite(Number(v))?Number(v):null;
const val=(r,k)=>{const q=r[k];return q==null?null:q*(metrics[k]?.[3]||1)};
const disp=(r,k)=>fmt(val(r,k),metrics[k][2]);
const icon='<svg fill="none" stroke="currentColor" viewBox="0 0 20 20" stroke-width="1.7"><path d="M10 2v11m-4-4 4 4 4-4M3 13v4h14v-4" /></svg>';
const state={dataset:'kestrel',offset:null,seed:101,all:[],methods:[],i:0,metric:'util_pct',scope:0,tab:'orders',tail:false,playing:0,group:'trade_plan'};
let run,grid,raw,n,revision=0,layout={},pendingResize;
const charts=()=>Object.values(layout);
function fail(e){el('hint').textContent='加载失败。'+e.message;el('hint').hidden=false;el('ui').hidden=true;console.error(e)}
async function unpack(data){
 if(!('DecompressionStream'in window)) throw Error('建议使用较新版本的 Chrome、Edge、Firefox 或 Safari 打开此离线文件。');
 const bytes=Uint8Array.from(atob(data),c=>c.charCodeAt(0));
 const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
 return await new Response(stream).json();
}
function fields(){
 const keys=state.scope?dcFields:marketFields;
 if(!keys.includes(state.metric)) state.metric='util_pct';
 const first=keys.slice(0,6);
 selectBtns('metrics',first.map(k=>[k,metrics[k][0]]),state.metric);
 const select=document.createElement('select');select.id='chooseMetric';select.setAttribute('aria-label','更多指标');
 el('metrics').appendChild(select);
 options('chooseMetric',[['','更多指标…'],...keys.slice(6).map(k=>[k,metrics[k][0]])],first.includes(state.metric)?'':state.metric);
 if(select.value)select.style.background='#e2efff';
 select.onchange=()=>{if(select.value){state.metric=select.value;redraw()}};
}
function selectCase(){
 const ds=uniq(payload.cases.map(c=>c.dataset)).sort((a,b)=>Number(b==='kestrel')-Number(a==='kestrel'));
 if(!ds.includes(state.dataset)) state.dataset=ds[0];
 selectBtns('dataset',ds.map(d=>[d,dataName[d]||d]),state.dataset);
 const relevant=payload.cases.filter(c=>c.dataset===state.dataset);
 const windows=numbers(relevant.map(c=>c.offset));
 if(!windows.includes(state.offset))state.offset=windows[0];
 options('window',windows.map((v,i)=>[v,'W'+(i+1)+' · +'+v+' h']),state.offset);
 const seeds=numbers(relevant.filter(c=>c.offset===state.offset).map(c=>c.seed));
 if(!seeds.includes(state.seed))state.seed=seeds[0];
 options('seed',seeds.map(i=>[i,i]),state.seed);
 return relevant.find(c=>c.offset===state.offset&&c.seed===state.seed)
}
async function load(){
 stop();
 const ver=++revision;
 const r=selectCase();
 const unpacked=await unpack(r.packed);
 if(ver!==revision)return;
 run=r;raw=unpacked;
 const order=k=>['NDANE','P2P-CSM','P2P-Local'].indexOf(k);
 state.all=[...run.methods].sort((a,b)=>order(a)-order(b));
 state.methods=state.methods.filter(m=>state.all.includes(m));
 if(!state.methods.length)state.methods=state.all.slice(0,2);
 grid=Object.fromEntries(state.all.map(m=>[m,Array.from({length:5},()=>[])]));
 for(let kind=0;kind<2;kind++){
   const labels=payload.headers[kind];
   for(const arr of raw[kind]){
     const row={};
     labels.forEach((k,i)=>{row[k]=['method','dataset','phase'].includes(k)?arr[i]:number(arr[i])});
     grid[row.method][row.dc||0][row.round-1]=row;
   }
 }
 for(const m of state.all){
   for(let dc=0;dc<=4;dc++){
     let total=0;
     for(const r of grid[m][dc]){
       total+=r.profit||0;
       r.cumulative_profit??=total;
     }
   }
 }
 el('methods').innerHTML=state.all.map((m,i)=>'<label style="color:'+tone(m)+';font-weight:650"><input type="checkbox" style="accent-color:'+tone(m)+'" value="'+i+'" '+(state.methods.includes(m)?'checked':'')+'>'+escape(m)+'</label>').join('');
 el('tail').disabled=run.count===run.active;
 el('tailText').textContent='含清尾 '+(run.count-run.active)+' h';
 el('footer').textContent=run.active+' 轮正式决策，另有 '+(run.count-run.active)+' 小时清尾。当前为单次回放，各窗口和种子可独立查看。';
 el('hint').hidden=true;el('ui').hidden=false;
 redraw();
 document.body.dataset.ready='1'
}
function labelTime(i){
 const t=i>=run.active?i-run.active:i;
 const h=t%24;
 return (i>=run.active?'清尾':'第')+(Math.floor(t/24)+1)+' 天 '+String(h).padStart(2,'0')+'–'+String(h+1).padStart(2,'0')+' 时';
}
function curves(){
 const arr=state.methods.map(m=>({label:m,color:tone(m),key:state.metric,values:grid[m][state.scope].slice(0,n).map(r=>val(r,state.metric))}));
 const delta=el('delta');
 delta.disabled=arr.length!==2;
 if(delta.disabled)delta.checked=false;
 el('deltaCheck').style.opacity=delta.disabled?'.5':'1';
 const shown=delta.checked?[{label:arr[1].label+' − '+arr[0].label,key:state.metric,color:'#71419a',
   values:arr[1].values.map((v,i)=>v==null||arr[0].values[i]==null?null:v-arr[0].values[i])}]:arr;
 draw('lines',shown,false);
 const keys=groups[state.group][2];let list=[];
 if(state.group==='trade_plan'){
  const target=state.methods.includes('P2P-CSM')?'P2P-CSM':state.methods[0];
  list=keys.map((k,i)=>({key:k,color:i?'#2364b4':'#ae580b',label:i?'实际分配':'计划委托',values:grid[target][0].slice(0,n).map(r=>val(r,k))}));
  el('miniHelp').innerHTML=escape(target)+'　<span style="color:#ae580b">● 计划委托</span>　<span style="color:#2364b4">● 实际分配</span>　按预计卡时计。'
 }else{
  const k=keys[0];
  list=state.methods.map(m=>({key:k,label:m,color:tone(m),values:grid[m][0].slice(0,n).map(r=>val(r,k))}));
  if(state.group==='price')list.push({key:'base_price',label:'外部基价',color:'#6d7784',dash:'5 4',values:grid[state.methods[0]][0].slice(0,n).map(r=>r.base_price)});
  el('miniHelp').innerHTML=legend()+ (state.group==='price'?'　<span style="color:#6d7784">- - 外部基价</span>':'')+'　'+escape(metrics[k][1]);
 }
 el('miniHelp').title=groups[state.group][1];
 draw('mini',list,true);
}
function legend(){return state.methods.map(m=>'<span style="color:'+tone(m)+'">● '+escape(m)+'</span>').join('　')}
function scale(values,integer=false,stay=false){
 let lo=Math.min(...values,0),hi=Math.max(...values,0);
 if(!stay&&values.length&&Math.min(...values)>0&&hi-Math.min(...values)>1e-9&&(hi-Math.min(...values))<hi*.35)lo=Math.min(...values);
 if(hi===lo)hi=lo+1;
 const rough=(hi-lo)/4,pow=Math.pow(10,Math.floor(Math.log10(rough)));
 const step=Math.max(integer?1:0,pow*[1,2,2.5,5,10].find(x=>x*pow>=rough));
 const first=Math.floor(lo/step),last=Math.ceil(hi/step);
 return {lo:first*step,hi:last*step,step,ticks:Array.from({length:last-first+1},(_,i)=>step*(first+i))};
}
function F(v){return Number(v.toFixed(2))}
function svgText(x,y,text,anchor='start',color='#536b7e',size=12,bold=400){
 return '<text x="'+F(x)+'" y="'+F(y)+'" text-anchor="'+anchor+'" style="font-size:'+size+'px;fill:'+color+';font-weight:'+bold+'">'+escape(text)+'</text>';
}
function segment(x,y,xx,yy,stroke='#dbe5ea',width=1,dash=''){
 return '<line x1="'+F(x)+'" y1="'+F(y)+'" x2="'+F(xx)+'" y2="'+F(yy)+'" stroke="'+stroke+'" stroke-width="'+width+'" stroke-dasharray="'+dash+'"/>';
}
function rect(x,y,w,h,fill,r=0){
 return '<rect x="'+F(x)+'" y="'+F(y)+'" width="'+F(w)+'" height="'+F(h)+'" rx="'+r+'" fill="'+fill+'"/>';
}
function draw(id,lines,small){
 const tag=el(id), w=Math.max(255,tag.parentNode.clientWidth), compact=w<500;
 const h=small?220:(compact?224:237);
 tag.setAttribute('viewBox','0 0 '+w+' '+h);
 const values=lines.flatMap(s=>s.values.filter(Number.isFinite)),axis=scale(values,metrics[lines[0].key][2]===0);
 const precision=Math.min(6,Math.max(0,-Math.floor(Math.log10(axis.step))+(Number.isInteger(Number(axis.step.toPrecision(7)))?0:1)));
 const text=axis.ticks.map(t=>fmt(t,precision));
 const x0=Math.max(26,Math.max(...text.map(t=>t.length))*6.9+10),x1=w-16,y0=14,y1=h-30;
 const x=i=>x0+i*(x1-x0)/Math.max(1,n-1);
 const y=v=>y1-(v-axis.lo)*(y1-y0)/(axis.hi-axis.lo);
 const from=x(run.active-.5);
 let html='';
 if(n>run.active){
   html+=rect(from,y0,x1-from,y1-y0,'#fcf3e5');
   html+=svgText(x1-4,y0+14,'清尾','end','#9f682f',11);
 }
 axis.ticks.forEach((v,i)=>{
    html+=segment(x0,y(v),x1,y(v),v===0?'#acc1d0':'#e3eaf0');
    html+=svgText(x0-8,y(v)+4,text[i],'end','#577083',11);
 });
 let ticks=[1];
 const gap=n>168?(compact?96:w<780?48:24):compact?48:24;
 for(let a=gap;a<n;a+=gap)if(n-a>=gap*.48)ticks.push(a);
 if(n!==1)ticks.push(n);
 ticks.forEach((k,i)=>{
   const xx=x(k-1);
   if(i>0)html+=segment(xx,y0,xx,y1,'#dfe8ed',1,'3 5');
   html+=svgText(xx,y1+20,String(k),'middle','#4e657a',11)
 });
 if(n>run.active)html+=segment(from,y0,from,y1,'#c3995e',1,'4 3');
 if(!values.length)html+=svgText((x0+x1)/2,h/2,'无可用记录','middle');
 lines.forEach((s,idx)=>{
    let first=true,p='';
    s.values.forEach((v,i)=>{if(v==null){first=true;return}p+=(first?'M':'L')+F(x(i))+' '+F(y(v));first=false});
    const style=lines.length>1&&idx===0?'stroke-width="2.6"':'stroke-width="1.9"';
    const identical=idx>0&&lines.slice(0,idx).some(l=>l.values.every((v,i)=>s.values[i]===v));
    html+='<path d="'+p+'" fill="none" stroke="'+s.color+'" stroke-linejoin="round" stroke-linecap="round" '+style+' stroke-dasharray="'+(s.dash||(identical?'4 5':''))+'" opacity=".94"/>';
 });
 html+='<g id="'+id+'Mark"></g><g id="'+id+'Hover"></g>';
 tag.innerHTML=html;
 const chart=layout[id]={id,tag,w,h,x,y,x0,x1,y0,y1,lines,tip:tag.nextElementSibling};
 const hit=e=>Math.min(n-1,Math.max(0,Math.round(((e.clientX-tag.getBoundingClientRect().left)-x0)*(n-1)/(x1-x0))));
 tag.onpointermove=e=>{if(e.pointerType!=='touch')hover(chart,hit(e))};
 tag.onpointerleave=()=>clearTip(chart);
 tag.onclick=e=>{stop();jump(hit(e));clearTip(chart)};
 tag.onpointerdown=e=>{if(e.pointerType==='touch'){stop();jump(hit(e));clearTip(chart)}};
 clearTip(chart);
}
function mark(c,index,hovering){
 const xx=c.x(index);
 let out=segment(xx,c.y0,xx,c.y1,hovering?'#728ea0':'#183a58',1.1,hovering?'4 3':'');
 c.lines.forEach((s,j)=>{
   const value=s.values[index];
   if(value==null)return;
   out+='<circle cx="'+F(xx)+'" cy="'+F(c.y(value))+'" r="'+(hovering?3:4.5)+'" fill="'+s.color+'" stroke="white" stroke-width="1.6"/>';
 });
 el(c.id+(hovering?'Hover':'Mark')).innerHTML=out;
}
function hover(c,index){
 mark(c,index,true);
 c.tip.innerHTML='<b>第 '+(index+1)+(index<run.active?' 轮':' 小时')+'</b><br>'+labelTime(index)+c.lines.map(s=>'<div><strong>'+fmt(s.values[index],metrics[s.key][2])+'</strong><i style="--tone:'+s.color+'"></i>'+escape(s.label)+'</div>').join('')+'<div style="color:#acd2da">'+escape(metrics[c.lines[0].key][1])+'</div>';
 c.tip.style.display='block';
 const width=c.tip.offsetWidth;
 c.tip.style.top='14px';
 c.tip.style.left=Math.max(0,c.x(index)+width+14<c.w?c.x(index)+13:c.x(index)-width-12)+'px'
}
function clearTip(c){c.tip.style.display='none';el(c.id+'Hover').innerHTML=''}

function redBars(){
 const key=el('barMetric').value, values=[], w=Math.max(255,el('dcBars').clientWidth),h=220, narrow=w<460;
 const barH=({1:24,2:16,3:11})[state.methods.length]||8;
 const gap=state.methods.length>2?2:4;
 const all=state.methods;
 (all).forEach((m,j)=>{for(let i=1;i<=4;i++)values.push({m,i,j,v:val(grid[m][i][state.i],key)})});
 const data=values.map(o=>o.v).filter(Number.isFinite);
 const lo=Math.min(...data,0),hi=Math.max(...data,0),left=lo<0?102:53,right=w-(hi>0?62:12);
 const x=v=>left+(v-lo)*(right-left)/(hi-lo||1),zero=x(0);
 let svg=segment(zero,6,zero,h-6,'#a4bdca');
 for(let i=1;i<=4;i++){
   let y=(i-.5)*h/4;
   svg+=svgText(0,y+5,'DC'+i,'start','#35546d',13,600);
   if(i<4)svg+=segment(0,i*h/4,w,i*h/4,'#e9eef2');
 }
 for(let {m,i,j,v} of values){
   const offset=(j-(all.length-1)/2)*(barH+gap);
   const cy=(i-.5)*h/4+offset;
   if(v==null)continue;
   const xx=x(v);
   svg+=rect(Math.min(zero,xx),cy-barH/2,Math.max(1,Math.abs(zero-xx)),barH,tone(m),2);
   svg+=svgText(xx+(v<0?-5:5),cy+3.8,fmt(v,metrics[key][2]),v<0?'end':'start',tone(m),narrow?10:11,650);
 }
 el('dcBars').innerHTML='<svg viewBox="0 0 '+w+' '+h+'" role="img" aria-label="各中心'+metrics[key][0]+'对比">'+svg+'</svg>';
 el('barLegend').innerHTML=legend()+'　'+metrics[key][1];
}
function summary(){
 const ms=state.methods;
 const common=['arrivals','backlog','running','trades','completed','ontime','failed','util_pct','price','profit','outer','inner','converged'];
 let html='<thead><tr><th>全市场</th>'+ms.map(m=>'<th style="color:'+tone(m)+'">'+escape(m)+'</th>').join('')+'</tr></thead><tbody>';
 for(const k of common){
    const label=({price:'均价',profit:'利润',util_pct:'利用率',inner:'内层迭代',outer:'外层迭代'})[k]||metrics[k][0];
    html+='<tr'+(['profit','trades'].includes(k)?' class="priority"':'')+'><td>'+label+'</td>';
    for(const m of ms){
       const r=grid[m][0][state.i];const noSolve=state.i>=run.active;
       const value=k==='converged'?(r[k]==null?'—':r[k]?'是':'未收敛'):disp(r,k)+(k==='util_pct'?'%':'');
       html+='<td'+(k==='converged'&&r[k]===0&&!noSolve?' class="warn"':'')+'>'+(noSolve&&['converged','outer','inner'].includes(k)?'—':value)+'</td>';
    }
    html+='</tr>';
 }
 el('roundTable').innerHTML=html+'</tbody>';
 el('missNote').textContent=state.i<run.active?'均价按 AUD/MWh 计，利润为四中心合计 AUD。内外层迭代用于求解本轮计划。':'清尾只处理存量任务及相关账款。此时不做新的决策，迭代及收敛状态不适用。'
}
function ledger(){
 const hidden=state.tab;
 const cols=custom[hidden];
 const ids=state.methods;
 let html='<thead><tr><th>中心</th><th>方法</th>'+cols.map(k=>'<th title="'+metrics[k][1]+'">'+metrics[k][0]+'</th>').join('')+'</tr></thead><tbody>';
 for(let dc=1;dc<=4;dc++){
    for(const m of ids){
       const row=grid[m][dc][state.i];
       html+='<tr class="'+(ids.at(-1)===m?'last ':'')+(state.scope===dc?'focus':'')+'"><td><button data-site="'+dc+'" title="显示 DC'+dc+' 的逐轮走势">DC'+dc+'</button></td><td style="color:'+tone(m)+'">'+escape(m)+'</td>'+cols.map(k=>'<td>'+disp(row,k)+'</td>').join('')+'</tr>'
    }
 }
 el('ledger').innerHTML=html+'</tbody>';
 el('ledgerSub').textContent=details[hidden]+' 点击中心编号切换上方折线图。';
}
function jump(i){
 state.i=Math.min(n-1,Math.max(0,Math.round(i)));
 const num=state.i+1;
 const active=num<=run.active;
 const focus=state.scope?'DC'+state.scope:'全市场';
 el('step').value=el('scrub').value=num;
 el('prev').disabled=num===1;el('next').disabled=num===n;
 el('when').textContent=labelTime(state.i);
 el('phase').textContent=active?'决策时段':'清尾第 '+(num-run.active)+' 小时';
 el('phase').className=active?'tag':'tag tail';
 el('stepUnit').textContent=active?'轮':'小时';
 const prefix='第 '+num+(active?' 轮':' 小时');
 el('snapTitle').textContent=prefix+' · 市场概况';
 el('dcTitle').textContent=prefix+' · 四中心对照';
 el('ledgerTitle').textContent=prefix+' · 中心明细';
 el('seriesValue').innerHTML=layout.lines.lines.map(l=>'<span style="color:'+l.color+'">'+escape(l.label)+'<b>'+fmt(l.values[state.i],metrics[l.key][2])+'</b></span>').join('');
 el('seriesUnit').textContent=focus+' · '+metrics[state.metric][0]+' ('+metrics[state.metric][1]+')';
 charts().forEach(c=>mark(c,state.i,false));
 redBars();summary();ledger();
}
function checkpoints(){
 const events=[['交易',r=>r.trades>0],['备用供电',r=>r.backup_mwh>1e-10],['未收敛',r=>r.phase==='test'&&r.converged===0]];
 const total=state.methods.map(m=>grid[m][0].slice(0,n));
 const view=el('actions');
 view.innerHTML='<div class="row"><b>跳至下一处</b>'+events.map(([name,test],i)=>{
   const steps=Array.from({length:n},(_,k)=>total.some(v=>test(v[k]))?k:-1).filter(k=>k>=0);
   return '<button data-steps="'+steps.join(',')+'" '+(!steps.length?'disabled':'')+'>'+name+' · '+steps.length+' h</button>';
 }).join('')+'</div><div>当前展示 '+n+' 小时，含 '+fmt(total[0].reduce((a,b)=>a+b.arrivals,0),0)+' 笔新订单。按所选方法的时段并集计数。</div>';
 view.onclick=e=>{
   const s=e.target.dataset.steps;if(!s)return;
   const indices=s.split(',').map(Number);
   stop();jump(indices.find(i=>i>state.i)??indices[0]);
 }
}
function redraw(){
 stop();n=state.tail?run.count:run.active;
 el('step').max=el('scrub').max=n;
 el('tail').checked=state.tail;
 fields();curves();checkpoints();jump(state.i)
}
function stop(){
 if(state.playing)clearInterval(state.playing);
 state.playing=0;el('play').textContent='▶ 播放';
}
function next(){
 if(state.i+1<n){jump(state.i+1)}
 if(state.i+1===n)stop();
}
function chartDownload(){
 const c=layout.lines;
 const w=Math.max(670,c.w+48),h=c.h+138;
 const x=(w-c.w)/2;
 const meta=(dataName[run.dataset]||run.dataset)+'  /  +'+run.offset+' h  /  种子 '+run.seed+'  /  '+n+' 小时';
 let content=rect(0,0,w,h,'#ffffff');
 content+=svgText(24,29,el('seriesUnit').textContent,'start','#183446',16,700);
 content+=svgText(24,53,meta,'start','#4a677c',12);
 c.lines.forEach((s,i)=>{const xx=24+i*(w-30)/3;
  content+=svgText(xx,78,s.label,'start',s.color,13,650)});
 clearTip(c);
 content+='<g transform="translate('+x+' 88)">'+c.tag.innerHTML+'</g>';
 content+=svgText(24,h-16,'横轴为逐小时回放序号。竖线指示第 '+(state.i+1)+' 个小时。'+(state.tail?'浅黄色区域为清尾。':''),'start','#547085',12);
 const svg='<svg xmlns="http://www.w3.org/2000/svg" width="'+w+'" height="'+h+'" viewBox="0 0 '+w+' '+h+'" font-family="Arial,Microsoft YaHei,PingFang SC,Noto Sans SC,sans-serif">'+content+'</svg>';
 const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([svg],{type:'image/svg+xml;charset=utf-8'}));
 a.download=[run.dataset,run.offset,run.seed,state.scope?'DC'+state.scope:'market',state.metric,state.i+1].join('_')+'.svg';
 document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),30000)
}
function save(kind){
 const headers=payload.headers[kind];
 const method=headers.indexOf('method'), round=headers.indexOf('round');
 const rows=raw[kind].filter(r=>state.methods.includes(r[method])&&+r[round]<=n);
 function cell(s){const v=String(s);return /[\n\r,"]/.test(v)?'"'+v.replaceAll('"','""')+'"':v}
 const text=[headers,...rows].map(row=>row.map(cell).join(',')).join('\r\n')+'\r\n';
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\ufeff',text],{type:'text/csv;charset=utf-8'}));
 a.download=[run.dataset,run.offset,run.seed,state.methods.join('_'),state.tail?'with_tail':'test',kind?'centers':'rounds'].join('_')+'.csv';
 document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),30000)
}
let lastLayoutWidth=0;
function boot(){
 el('delta').onchange=redraw;
 el('svg').onclick=chartDownload;
 el('exportRuns').innerHTML=icon+'导出逐轮 CSV';el('exportSites').innerHTML=icon+'导出中心 CSV';
 el('exportRuns').onclick=()=>raw&&save(0);el('exportSites').onclick=()=>raw&&save(1);
 el('dataset').onclick=e=>{if(e.target.dataset.key){state.dataset=e.target.dataset.key;state.offset=null;load().catch(fail)}};
 el('window').onchange=e=>{state.offset=+e.target.value;load().catch(fail)};
 el('seed').onchange=e=>{state.seed=+e.target.value;load().catch(fail)};
 el('tail').onchange=e=>{state.tail=e.target.checked;redraw()};
 el('scope').onchange=e=>{state.scope=+e.target.value;redraw()};
 el('metrics').onclick=e=>{if(e.target.dataset.key){state.metric=e.target.dataset.key;redraw()}};
 el('methods').onchange=e=>{
   const check=[...el('methods').querySelectorAll('input:checked')];
   if(!check.length){e.target.checked=true;return}
   state.methods=check.map(i=>state.all[+i.value]);
   redraw()
 };
 el('scrub').oninput=e=>{stop();jump(+e.target.value-1)};
 el('step').onchange=e=>{stop();jump(+e.target.value-1)};
 el('step').onkeydown=e=>{if(e.key==='Enter') e.target.blur()};
 el('prev').onclick=()=>{stop();jump(state.i-1)};
 el('next').onclick=()=>{stop();next()};
 el('play').onclick=()=>{
   if(state.playing){stop();return}
   if(state.i+1===n)jump(0);
   el('play').textContent='Ⅱ 暂停';state.playing=setInterval(next,640);
 };
 document.addEventListener('keydown',e=>{
   if(!run||['INPUT','SELECT','TEXTAREA'].includes(e.target.tagName)||e.ctrlKey||e.altKey||e.metaKey)return;
   if(['ArrowRight','ArrowLeft'].includes(e.key)){stop();jump(state.i+(e.key==='ArrowRight'?1:-1));e.preventDefault()}
 });
 window.addEventListener('resize',()=>{
    if(!run||window.innerWidth===lastLayoutWidth)return;
    lastLayoutWidth=innerWidth;clearTimeout(pendingResize);pendingResize=setTimeout(()=>{curves();jump(state.i)},100);
 });
 document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()});
 selectBtns('ledgerTabs',Object.entries(tabNames),state.tab);
 el('ledgerTabs').onclick=e=>{if(e.target.dataset.key){state.tab=e.target.dataset.key;selectBtns('ledgerTabs',Object.entries(tabNames),state.tab);ledger()}};
 el('ledger').onclick=e=>{
    if(e.target.dataset.site){
       state.scope=+e.target.dataset.site;el('scope').value=state.scope;redraw();
       el('scope').scrollIntoView({block:'center',behavior:'smooth'})
    }
 };
 options('barMetric',dcFields.map(k=>[k,metrics[k][0]]),'profit');
 el('barMetric').onchange=redBars;
 options('miniMetric',Object.keys(groups).map(k=>[k,groups[k][0]]),state.group);
 el('miniMetric').onchange=e=>{state.group=e.target.value;curves();jump(state.i)};
 el('tradeTitle').textContent='跨中心交易与电网';
 load().catch(fail);
}
boot()
</script>
</body></html>
"""


def build(folder=ROOT/'results', output=ROOT/'dashboard.html'):
    payload = pack(folder)
    source = PAGE.replace('__PAYLOAD__', json.dumps(payload, ensure_ascii=False, separators=(',',':')).replace('<', r'\u003c'))
    output.write_text(source,encoding='utf-8')
    print(f"{output}  {len(payload['cases'])} paired initial conditions, {len(source.encode())/1e6:.2f} MB")


if __name__ == '__main__':
    build()
