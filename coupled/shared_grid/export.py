"""Build the shared-grid experiment workbooks and plots from saved runs only."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import os
from math import sqrt
import json
import unicodedata

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.page import PageMargins

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
FIG = ROOT / "figures"
DATA = {"kestrel": "Kestrel H100", "alibaba": "Alibaba Spot A100"}
TIERS = {"original": "原始", "loose": "宽松", "medium": "中等", "tight": "紧张"}
METHODS = {
    "S1": "S1  本地执行 · 固定价",
    "S3": "S3  本地执行 · 反馈价",
    "ND": "NDANE  本地执行 · 反馈价",
    "S2": "S2  双边交易 · 固定价",
    "S4": "S4  双边交易 · 反馈价",
}
LABELS = {
    "dataset": "任务轨迹", "tier": "供电档位", "method": "方法", "seed": "种子",
    "profit": "经营利润 ↑\nAUD/中心", "cost": "单位交付成本 ↓\nAUD/按时 GPU·h",
    "coverage": "按时工作量覆盖率 ↑\n%", "peak": "系统峰值负荷 ↓\nMW",
    "plan_over": "计划线路越限率 ↓\n%", "dc_peak": "中心聚合峰值\nMW",
    "actual_over": "实际线路越限率\n%", "max_loading": "最大线路负载率\n%",
    "voltage_min": "最低电压\np.u.", "F_MW": "剩余供电上限 F\nMW",
    "shared_util": "共享容量利用率\n%", "blocked_pct": "供电阻塞\n小时占比 %", "binding_pct": "实时阻塞时长\n占比 %",
    "hit_pct": "首次计划超共享上限\n小时占比 %", "pre_mwh": "纠偏前超限电量\nMWh",
    "actual_mwh": "实际超限电量\nMWh", "price_mae": "节点电价相对基价\n平均绝对差 AUD/MWh",
    "price_max": "节点电价相对基价\n最大绝对差 AUD/MWh",
    "convergence": "求解收敛率\n日占比 %", "infeasible": "域内不可行率\n日占比 %",
    "corrected": "纠偏小时占比\n%", "utilization": "GPU 利用率\n%",
    "sla": "订单违约率\n%", "electricity": "购电支出\nAUD", "energy": "用电量\nMWh",
    "traded": "实际交易量\nGPU·h", "planned": "计划交易量\nGPU·h",
    "unassigned": "未分配额度\nGPU·h", "migrated": "迁移任务数", "unfinished": "未完成任务数",
    "busy": "实际忙卡时\nGPU·h", "jobs": "到达订单数", "dc": "中心", "gpu": "GPU 数",
    "customer": "客户收入\nAUD", "fines": "SLA 罚金\nAUD", "transfer": "外部传输费\nAUD",
    "sold": "出售收入\nAUD", "purchased": "采购成本\nAUD", "sell_h": "实际卖出\nGPU·h",
    "buy_h": "实际买入\nGPU·h", "contrast": "配对对照", "metric": "指标及差值单位",
    "mean": "配对均值", "sd": "样本标准差", "low": "95% 下限", "high": "95% 上限",
    "location_pct": "执行地点变化\n订单占比 %", "time_pct": "开工时间变化\n订单占比 %",
    "power_mae": "平均绝对功率差\nMW", "price_pair": "平均绝对电价差\nAUD/MWh",
    "quantile": "参考负荷分位数", "expected_pct": "参考期预期超限\n小时占比 %",
    "idle_MW": "全空闲功率\nMW", "full_MW": "全忙功率\nMW",
    "prefix_h": "校准时长\nh", "prefix_jobs": "校准订单数", "test_jobs": "留出订单数",
    "kappa": "系数 κ", "window": "窗口", "n": "配对数", "net": "算力交易净额\nAUD",
    "balanced": "账本残差\nAUD", "statistic": "统计量",
}
EFFECTS = {
    "trade": "交易   S4 − S3",
    "feedback": "电价反馈   S4 − S2",
    "interaction": "交互   S4 − S3 − S2 + S1",
    "ND-S3": "同权本地调度   ND − S3",
    **{f"{m}-original": f"{m}   当前档 − 原始" for m in METHODS},
}
MAIN = ["profit", "cost", "coverage", "peak", "plan_over"]
KEYS = ["dataset", "tier", "method"]
ACCOUNT = ["profit", "customer", "fines", "electricity", "transfer", "sold", "purchased", "net",
           "buy_h", "sell_h", "gpu", "jobs", "utilization", "sla", "energy", "scarcity_charge"]
BLUE, TEAL, INK, PALE = "123449", "007769", "203C4F", "EDF4F7"
RUST = "A04322"
BG = {"ND": "E2F4F0", "S4": "E8F2FB"}
METRIC_PRECISION = {"profit": 2, "cost": 6, "coverage": 4, "peak": 6, "plan_over": 5}
METHOD_COLORS = {"S1": "#68788E", "S3": "#286498", "ND": "#00796A",
                 "S2": "#B86F29", "S4": "#973946"}
CONFIG = json.loads((ROOT / "config.json").read_text())
SEEDS = CONFIG["seeds"]
CAL_DAYS = CONFIG["calibration_days"]



def stats(x, keys, cols):
    """Keep means and sample deviations numeric for use in further analyses."""
    by = x.groupby(keys, observed=True, sort=False)[cols]
    frames = []
    for tag, df in [("均值", by.mean()), ("样本标准差", by.std(ddof=1))]:
        df = df.reset_index()
        df.insert(len(keys), "statistic", tag)
        frames.append(df)
    return pd.concat(frames).sort_index(kind="stable").reset_index(drop=True)


def cap_text(df):
    vals = df["F_MW"].dropna().unique()
    if len(vals) > 1:
        raise ValueError("Different capacities for matched runs")
    if len(vals) == 0 or not np.isfinite(vals[0]):
        return "仅保留原网络限制"
    return f"共享供电上限 F = {vals[0]:.8f} MW"


def fmt_pm(vals, digits):
    if vals.isna().any():
        return "NA"
    return f"{vals.mean():,.{digits}f} ± {vals.std(ddof=1):,.{digits}f}".replace("-", "−")


def chars(x):
    return sum(2 if unicodedata.east_asian_width(c) in "WFA" else 1 for c in str(x))


@lru_cache(None)
def font(fg=INK, bold=False, size=10):
    return Font(name="Microsoft YaHei", size=size, color="FF" + fg, bold=bold)


@lru_cache(None)
def align(direction, wrap=False):
    return Alignment(horizontal=direction, vertical="center", wrap_text=wrap, indent=1)


@lru_cache(None)
def fill(bg):
    return PatternFill(patternType="solid", fgColor="FF" + bg)


def put(ws, row, col, value, *, bg="FFFFFF", fg=INK, bold=False, size=10, direction="left", wrap=False):
    cell = ws.cell(row, col)
    if isinstance(value, np.generic):
        value = value.item()
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if pd.isna(value) or (is_number and not np.isfinite(value)):
        value = "NA"
    cell.value = value
    cell.fill = fill(bg)
    cell.font = font(fg, bold, size)
    cell.alignment = align(direction, wrap)
    return cell


def make_sheet(book, label, widths, freeze, fit=0, color=TEAL):
    ws = book.create_sheet(label)
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = 85
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.sheet_properties.tabColor = "FF" + color
    ws.page_setup.orientation = "landscape"
    ws.page_setup.paperSize = ws.PAPERSIZE_A3
    ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = 1, fit
    ws.page_margins = PageMargins(left=0.28, right=0.28, top=0.48, bottom=0.42, header=0.22, footer=0.2)
    ws.oddFooter.left.text = "Shared grid    /    &A"
    ws.oddFooter.right.text = "&P / &N"
    ws.freeze_panes = freeze
    for col, width in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(col)].width = width
    return ws


def band(ws, row, text, style="note", end=None):
    styles = {
        "title": (BLUE, "FFFFFF", 15, 36),
        "section": (TEAL, "FFFFFF", 11, 24),
        "note": (PALE, "2D5067", 10, 33),
        "warn": ("FFF1E9", RUST, 10, 32),
    }
    bg, fg, size, height = styles[style]
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=end or len(ws.column_dimensions))
    put(ws, row, 1, text, fg=fg, bg=bg, bold=style in ("section", "title"), size=size, wrap=True)
    ws.row_dimensions[row].height = height


def header(ws, row, keys):
    for col, k in enumerate(keys, 1):
        put(ws, row, col, LABELS.get(k, k), bg="25536E", fg="FFFFFF", bold=True,
            direction="center", wrap=True, size=9)
    ws.row_dimensions[row].height = 36


def main_tab(book, df, d, hold=False):
    data = df[df.dataset == d]
    name = ("留出 · " if hold else "") + DATA[d]
    ws = make_sheet(book, name, [35, 28, 28, 26, 26, 26], "B4", 1, "79578A" if hold else TEAL)
    band(ws, 1, DATA[d] + "    /    " + ("严格留出期" if hold else "全窗口 B75")
         + "    /    共享电网五项指标", "title")
    band(ws, 2, "各档分别汇总种子 101–105 的均值 ± 样本标准差。经营利润按每中心每窗口计，其余四项按全市场计。"
         + ("校准期后独立冷启动，用于判断容量效应。" if hold else "全窗口包含容量校准期，另见留出页。"))
    header(ws, 3, ["方法与决策权限"] + MAIN)
    row = 4
    for tier, text in TIERS.items():
        subset = data[data.tier == tier]
        band(ws, row, text + "    /    " + cap_text(subset), "section")
        row += 1
        for m, name in METHODS.items():
            v = subset[subset.method == m]
            if sorted(v.seed.tolist()) != SEEDS:
                raise ValueError(f"Incomplete group {d}/{tier}/{m}")
            for col, item in enumerate([name] + [fmt_pm(v[k], METRIC_PRECISION[k]) for k in MAIN], 1):
                put(ws, row, col, item, bg=BG.get(m, "F4F8FA" if row % 2 else "FFFFFF"),
                    fg=TEAL if m == "ND" else INK, bold=m in BG, direction="left" if col == 1 else "right")
            ws.row_dimensions[row].height = 22
            row += 1
    band(ws, row, "S1–S4 为 P2P-CSM 批任务适配及机制对照，ND 为 NDANE 本地调度适配。"
         "同权比较用 ND 与 S3。S2、S4 可交易，单独阅读。底色标注两种适配方法，不代表优劣。", "warn")
    band(ws, row + 1, "固定价按小时回放 NSW1。跨档、跨方法的利润与覆盖率变化应读取配对表。"
         "成本分母仅包括按时交付卡时。覆盖率按原始任务基准卡时加权。")
    if hold and data.failed_days.sum():
        band(ws, row + 2, failure_note(data), "warn")
    ws.print_title_rows = "1:3"


def failure_note(frame):
    notes = []
    for row in frame[frame.failed_days > 0].itertuples():
        status = pd.read_csv(R / "holdout" / row.dataset / row.tier / str(row.seed) / row.method / "days.csv")
        days = "、".join(str(int(d)+1) for d in status.loc[~status.ok, "day"])
        notes.append(f"{DATA[row.dataset]} {TIERS[row.tier]}档 {row.method} 种子 {row.seed} 第 {days} 日未收敛")
    return ("。".join(notes) + "。保留末轮安全纠偏后的结果。") if notes else ""


def formatted_column(key, val):
    if key == "dataset":
        return DATA.get(val, val)
    if key == "tier":
        return TIERS.get(val, val)
    if key == "dc":
        return f"DC{int(val)}"
    if key == "contrast":
        return EFFECTS.get(val, val)
    if key == "metric":
        return LABELS.get(val, val).replace("\n", " · ").replace(" ↑", "").replace(" ↓", "").replace("%", "百分点")
    return val


def numeric_format(key):
    if key in {"seed", "n", "prefix_h", "prefix_jobs", "test_jobs", "days", "hours", "failed_days", "admm_fail_days", "deferred_jobs", "congestion_days", "final_infeasible", "t0"}:
        return "0"
    if key in {"gpu", "jobs", "migrated", "unfinished"}:
        return "#,##0.00"
    if key in {"F_MW", "idle_MW", "full_MW"}:
        return "0.0000000000"
    if key in {"mean", "sd", "low", "high", "price_mae", "price_pair", "price_max", "power_mae", "balanced"}:
        return '#,##0.00000000;[Red]-#,##0.00000000;0'
    if key in {"profit", "customer", "sold", "purchased", "net", "transfer", "fines", "electricity"}:
        return '#,##0.00;[Red]-#,##0.00;0'
    return '#,##0.000000;[Red]-#,##0.000000;0'


def numeric_tab(book, name, df, text, frozen=3, color="35628A"):
    df = df.reset_index(drop=True)
    columns = df.columns
    widths = []
    for k in columns:
        heading = max(chars(s) for s in LABELS.get(k, k).splitlines())
        width = max(21 if k in {"mean", "sd", "low", "high"} else 18, heading + 5)
        if df[k].dtype.kind not in "fi" or k == "dc":
            width = max(width, max((chars(formatted_column(k, v)) + 6 for v in df[k].unique()), default=0))
        if k in ("dataset", "tier", "method", "seed", "n", "dc", "window", "statistic"):
            width = max(heading + 5, {"dataset": 24, "window": 15, "statistic": 16}.get(k, 12))
        widths.append(width)
    ws = make_sheet(book, name, widths, f"{get_column_letter(frozen + 1)}4", color=color)
    end = min(len(columns), next((idx for idx in range(1, len(widths)) if sum(widths[:idx]) >= 142), len(widths)))
    band(ws, 1, name + "    /    共享电网    ·    B75", "title", end)
    band(ws, 2, text, end=end)
    header(ws, 3, columns)
    ws.print_title_rows = "1:3"
    ws.print_title_cols = f"A:{get_column_letter(frozen)}"
    for r, values in enumerate(df.itertuples(index=False, name=None), 4):
        stripe = "F1F6F9" if r % 2 else "FFFFFF"
        for c, (k, val) in enumerate(zip(columns, values), 1):
            item = formatted_column(k, val)
            is_num = isinstance(item, (int, float, np.number))
            cell = put(ws, r, c, item, bg=stripe, bold=k in {"method", "dc", "mean", "profit"},
                       fg=TEAL if k in {"method", "dc"} else INK, direction="right" if is_num else "left")
            if is_num:
                cell.number_format = "0.00E+00" if 0 < abs(item) < 1e-7 and k != "balanced" else numeric_format(k)
        ws.row_dimensions[r].height = 19
    ws.auto_filter.ref = f"A3:{get_column_letter(len(columns))}{3+len(df)}"
    return ws


def sort_frame(df):
    """Stable presentation order without changing the raw files."""
    def rank(col):
        order = {"dataset": DATA, "tier": TIERS, "method": METHODS,
                 "metric": MAIN, "contrast": EFFECTS}.get(col.name)
        if order is None:
            return col
        return col.map({k: i for i, k in enumerate(order)}).fillna(len(order))

    keys = [k for k in [*KEYS, "contrast", "dc", "metric", "seed"] if k in df]
    return df.sort_values(keys, key=rank, kind="stable").reset_index(drop=True)


def read(name):
    return sort_frame(pd.read_csv(R / (name + ".csv")))


def paired_table(c):
    """Paired profit effects for each operator. Four centers are not replicates."""
    result = []
    for (dataset, dc), block in c.groupby(["dataset", "dc"]):
        pivot = block.pivot(index="seed", columns=["tier", "method"], values="profit")
        if sorted(pivot.index) != SEEDS or pivot.isna().any().any():
            raise ValueError("Unpaired center records")
        for tier in TIERS:
            tab = pivot[tier]
            pairs = {
                "trade": tab.S4 - tab.S3, "feedback": tab.S4 - tab.S2,
                "interaction": (tab.S4 - tab.S3) - (tab.S2 - tab.S1), "ND-S3": tab.ND - tab.S3,
            }
            if tier != "original":
                pairs.update({m + "-original": tab[m] - pivot["original"][m] for m in METHODS})
            for contrast, x in pairs.items():
                n = len(x)
                mu, sd = x.mean(), x.std(ddof=1)
                width = student_t.ppf(0.975, n - 1) * sd / sqrt(n)
                result.append(dict(dataset=dataset, tier=tier, dc=dc, contrast=contrast, n=n, mean=mu,
                                   sd=sd, low=mu - width, high=mu + width))
    return sort_frame(pd.DataFrame(result))


def save_checked(book, filename, tab, rows):
    target = ROOT / (filename + ".xlsx")
    book.save(target)
    wb = load_workbook(target, read_only=True)
    if wb[tab].max_row != len(rows) + 3 or len(wb.sheetnames) != len(book.sheetnames):
        raise RuntimeError(f"Failed spreadsheet validation {filename}")
    wb.close()


def books(main, center):
    workbook = Workbook()
    workbook.remove(workbook.active)
    workbook.properties.title = "共享线路约束下的中心调度与交易"
    workbook.properties.creator = "Shared grid"
    holdout = read("holdout")
    for hold, df in [(False, main), (True, holdout)]:
        for d in DATA:
            main_tab(workbook, df, d, hold)
    numeric_tab(workbook, "容量校准", read("calibration"),
                "按无附加供电约束的本地参考功率分位数设定 F。预期超限比例仅用各轨迹前缀估计。"
                "剩余容量已扣除背景。原始档保留原网络限额，无额外 F。", frozen=2)
    failure = failure_note(holdout)
    pair_msg = ("按相同种子做差后计算双侧 95% t 区间。百分比指标的差值按百分点计。"
                "正数表示按对照列所示顺序相减为正，改善方向以主表箭头为准。")
    numeric_tab(workbook, "全窗配对效应", read("effects"), "全窗口。"+pair_msg, color="734E82")
    numeric_tab(workbook, "留出配对效应", read("holdout_effects"), "校准后冷启动。按种子做差计算 95% t 区间。"+failure, color="734E82")
    diagnostics = ["F_MW", "shared_util", "hit_pct", "corrected", "blocked_pct", "binding_pct",
                   "pre_mwh", "actual_mwh", "dc_peak", "actual_over", "max_loading",
                   "voltage_min", "price_mae", "price_max", "convergence", "infeasible",
                   "traded", "planned", "unassigned", "utilization", "sla"]
    for hold, df in [(False, main), (True, holdout)]:
        tag, prefix = ("留出", "holdout_") if hold else ("全窗", "")
        flag = failure if hold else ""
        summary = stats(df, KEYS, MAIN + diagnostics)
        for name, keys, desc in [
            ("主表数值", MAIN, "五项指标按五个种子分别汇总。"),
            ("电网诊断", diagnostics, "阻塞小时按是否受阻计，阻塞时长按事件积分。域内不可行指需额外延期。")
        ]:
            numeric_tab(workbook, tag + name, summary[KEYS + ["statistic"] + keys], desc+flag)
        acts = read(prefix+"actions").rename(columns={"price_mae":"price_pair"})
        desc = "地点和开工时间按相同订单比较。若仅一方曾开工也计入时间变化。"+flag
        diff_cols = ["location_pct", "time_pct", "power_mae", "price_pair",
                     "delay_l1", "bid_mae", "trade_l1", "rights_mae"]
        numeric_tab(workbook, tag+"执行差异", stats(acts, ["dataset","tier","contrast"], diff_cols), desc)
        numeric_tab(workbook, tag+"执行差异明细", acts, desc)
        rest = [k for k in df if k not in KEYS + ["seed"] + MAIN]
        fields = KEYS + ["seed"] + MAIN + rest
        numeric_tab(workbook, tag+"逐种子", df[fields], "原始档共享 F 缺省。未完成任务留在基准工作量中。"+flag)
    save_checked(workbook, "main_results", "全窗逐种子", main)

    b = Workbook()
    b.remove(b.active)
    b.properties.title = "各算力中心经营结果"
    b.properties.creator = "Shared grid"
    for hold, df, operators in [(False, main, center), (True, holdout, read("holdout_centers"))]:
        center_tabs(b, operators.copy(), df, hold, failure if hold else "")
    save_checked(b, "center_results", "全窗中心逐种子", center)


def center_tabs(b, center, main, hold, failure):
    tag = "留出" if hold else "全窗"
    center["net"] = center.sold - center.purchased
    center["balanced"] = (center.customer + center.net - center.fines - center.transfer
                          - center.electricity - center.profit)
    if center.balanced.abs().max() > 1e-6:
        raise ValueError("Operator ledger does not balance")
    checks = center.groupby(KEYS + ["seed"]).agg(dict(net="sum", profit="mean", sell_h="sum", buy_h="sum"))
    if not np.allclose(checks.net, 0, atol=1e-6) or not np.allclose(checks.sell_h, checks.buy_h, atol=1e-6):
        raise ValueError("Internal trades do not balance")
    np.testing.assert_allclose(checks.profit, main.set_index(KEYS + ["seed"]).profit.sort_index(), atol=1e-6)
    centers = KEYS + ["dc"]
    for d in DATA:
        frame = center[center.dataset == d].groupby(["tier", "method", "dc"], sort=False)[
            ["profit", "buy_h", "sell_h", "electricity", "fines", "jobs", "utilization"]].mean().reset_index()
        desc = ("校准后独立冷启动。" if hold else "全窗口含校准期。")+"每中心按五个种子取均值。"
        numeric_tab(b, tag+" · "+DATA[d], frame, desc + (failure if DATA[d] in failure and hold else
                    "买卖按实际远程卡时计。客户收入及罚金归签约方，购电支出归执行方。"), color=TEAL)
    numeric_tab(b, tag+"中心利润配对", paired_table(center),
                "利润配对差，单位 AUD。对五个配对种子计算双侧 95% t 区间。"+failure)
    numeric_tab(b, tag+"账本汇总", stats(center, centers, ACCOUNT),
                "交易净额等于出售收入减采购成本。电费已含稀缺附加费。"+failure)
    numeric_tab(b, tag+"中心逐种子", center[centers + ["seed"] + ACCOUNT + ["balanced"]],
                "金额均为 AUD。残差为收入加交易净额减支出、罚金和利润。"+failure)


# Use installed CJK fonts when possible and English captions if none are available.
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager as fm, pyplot as plt, ticker
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D

COLORS = ["#13659D", "#CC6138", "#007669", "#714585", "#766127", "#475D70"]
CJK = False
NAVY, GRAY, CYAN, ORANGE = "#123449", "#456274", "#007769", "#B45121"


def set_style():
    global CJK
    regular = os.environ.get("CJK_FONT")
    font = None
    for candidate in [regular, ROOT / "fonts/noto400.ttf", ROOT / "fonts/NotoSansSC-Regular.ttf"]:
        if candidate and Path(candidate).is_file():
            fm.fontManager.addfont(candidate)
            font = fm.FontProperties(fname=candidate).get_name()
            bold = Path(candidate).with_name("noto700.ttf")
            if bold.is_file():
                fm.fontManager.addfont(bold)
            break
    if not font:
        names = {f.name for f in fm.fontManager.ttflist}
        font = next((name for name in ("Noto Sans CJK SC", "Noto Sans SC", "Source Han Sans SC",
                                        "Microsoft YaHei", "PingFang SC", "SimHei") if name in names), None)
    CJK = bool(font)
    mpl.rcParams.update({
        "font.family": font or "DejaVu Sans", "font.size": 10, "axes.unicode_minus": False,
        "figure.dpi": 105, "pdf.fonttype": 42, "savefig.dpi": 200,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": "#BACED7", "axes.labelcolor": GRAY, "text.color": NAVY,
        "axes.titlecolor": NAVY, "axes.titleweight": "bold", "legend.frameon": False,
        "axes.axisbelow": True, "xtick.color": GRAY, "ytick.color": GRAY, "xtick.labelsize": 9,
        "ytick.labelsize": 9, "grid.color": "#DCE6EB", "grid.linewidth": .65, "lines.linewidth": 1.6,
    })


def local(zh, en):
    return zh if CJK else en


def tier_label(tier):
    return local(TIERS[tier], tier.capitalize())


def canvas(dataset, title, subtitle, height=4.8):
    f = plt.figure(figsize=(11.2, height))
    f.text(.04, .91, DATA[dataset] + "    /    " + title, size=15.8, weight="bold")
    f.text(.04, .846, subtitle, color=GRAY, size=10)
    return f


def save(f, key):
    FIG.mkdir(exist_ok=True, parents=True)
    for ext in [".pdf", ".png"]:
        f.savefig(FIG / (key + ext), facecolor="white")
    plt.close(f)


def trade_matrix(dataset, center):
    N = center.dc.nunique()
    mats = []
    for seed in SEEDS:
        j = pd.read_parquet(R / dataset / "medium" / str(seed) / "S4/jobs.parquet",
                            columns=["owner", "executor", "worked"])
        mat = np.zeros((N, N))
        np.add.at(mat, (j.owner - 1, j.executor - 1), j.worked)
        np.fill_diagonal(mat, 0.)
        check = center[(center.tier == "medium") & (center.method == "S4") & (center.seed == seed)].sort_values("dc")
        np.testing.assert_allclose(mat.sum(0), check.sell_h, atol=1e-6)
        np.testing.assert_allclose(mat.sum(1), check.buy_h, atol=1e-6)
        mats.append(mat)
    return np.mean(mats, axis=0)


def plot_network(dataset, center):
    mat = trade_matrix(dataset, center)
    N = len(mat)
    names = [f"DC{i+1}" for i in range(N)]
    title = local("实际跨中心算力交易网络", "Metered compute transfers")
    sub = local("S4  ·  中等供电  ·  全窗口五种子均值。箭头从原签约方指向执行方，线宽随交易量增加。对角线为本地任务。",
                "S4  /  Medium  /  Full-window means over five seeds. Arrows run from buyer to seller. Diagonal denotes local jobs.")
    f = canvas(dataset, title, sub)
    ax = f.add_axes([.055, .105, .40, .665])
    ax.set(xlim=(-1.72, 1.72), ylim=(-1.49, 1.49))
    ax.set_aspect("equal")
    ax.set_axis_off()
    top = mat.max() or 1
    angles = np.pi / 2 - np.pi * (2 * np.arange(N) - 1) / N
    xy = 1.25 * np.c_[np.cos(angles), np.sin(angles)]
    for i, j in zip(*np.nonzero(mat)):
        ratio = mat[i, j] / top
        ax.add_patch(FancyArrowPatch(
            xy[i], xy[j], connectionstyle="arc3,rad=0.19", arrowstyle="-|>", shrinkA=18, shrinkB=18,
            lw=.6 + 4*np.sqrt(ratio), mutation_scale=10 + 5*np.sqrt(ratio), alpha=.85,
            color="#467B94", zorder=1))
    bal = mat.sum(1) - mat.sum(0)
    for i, ((x, y), b) in enumerate(zip(xy, bal)):
        color = ORANGE if b > 1e-8 else CYAN if b < -1e-8 else GRAY
        ax.scatter(x, y, s=1100 if N <= 5 else 720, color=color, zorder=3)
        ax.text(x, y, names[i], color="white", ha="center", va="center", fontsize=9.8, weight="bold")
    leg = [Line2D([0], [0], marker="o", color=color, ls="", ms=8)
           for color in [ORANGE, CYAN, GRAY]]
    ax.legend(leg, local(["净买方", "净卖方", "净额为零"], ["Net buyer", "Net seller", "Balanced"]),
              loc="lower center", ncol=3, bbox_to_anchor=(.5, -.137), handletextpad=.3, columnspacing=.8,
              fontsize=9)
    b = f.add_axes([.56, .12, .365, .622])
    cmap = LinearSegmentedColormap.from_list("market", ["#EEF5F5", "#78BFB4", "#006455"])
    b.imshow(mat, cmap=cmap, vmin=0, vmax=top, aspect="auto")
    b.tick_params(axis="both", which="both", length=0)
    b.set_xticks(range(N), names)
    b.set_yticks(range(N), names)
    b.set_title(local("行买入，列卖出  /  GPU·h", "Buyer rows, seller columns  /  GPU·h"), fontsize=11, pad=10)
    for i, j in np.ndindex(N, N):
        x = mat[i, j]
        label = "—" if i == j else ("<0.1" if 0 < x < .1 else f"{x:,.1f}")
        b.text(j, i, label, ha="center", va="center", weight="bold" if x > .5*top else "normal",
               color="white" if x > .65*top else NAVY, fontsize=10)
    for sep in np.arange(.5, N, 1):
        b.axvline(sep, color="white", lw=1.5)
        b.axhline(sep, color="white", lw=1.5)
    save(f, dataset + "_trade")


def hour_samples(dataset):
    first = CAL_DAYS[dataset] * 24
    period = slice(first, first + 7*24)
    traces = {}
    for tier in ("original", "medium"):
        with np.load(R / dataset / tier / "101/S4/hourly.npz") as raw:
            traces[tier] = {k: raw[k][period] for k in
                            ("actual", "actual_rate", "confirmed", "x", "instant_peak", "blocked_h", "rrp")}
    np.testing.assert_allclose(traces["original"]["rrp"], traces["medium"]["rrp"])
    return traces


def day_axis(a, d, labels=True):
    first = CAL_DAYS[d] + 1
    a.set_xlim(0, 168)
    a.set_xticks(np.arange(0, 168, 24), [f"D{i}" for i in range(first, first+7)])
    a.tick_params(which="major", axis="x", labelbottom=labels, length=0, pad=5)
    a.grid(axis="both")
    a.yaxis.set_major_locator(ticker.MaxNLocator(4))
    a.tick_params(which="major", axis="y", length=0)


def clock_caption(d):
    lo, hi = CAL_DAYS[d] + 1, CAL_DAYS[d] + 7
    return local(f"S4  ·  全窗口种子 101  ·  第 {lo} 至 {hi} 日。", f"S4  /  Full-window seed 101  /  Days {lo}–{hi}. ")


def plot_power(d, traces):
    title = local("各中心逐小时用电功率", "Hourly power by data center")
    subtitle = clock_caption(d)+local("每行对应同一中心，单位为 kW，包含基础功耗和制冷。两栏共用相同纵轴。",
                                     "One row per center. Same power scale in kW across panels, including idle IT and cooling.")
    n = traces["medium"]["actual"].shape[1]
    f = canvas(d, title, subtitle, max(4.8, 1.4 + .84*n))
    gs = f.add_gridspec(n, 2, left=.10, right=.972, bottom=.105, top=.714, wspace=.126, hspace=.16)
    ymax = 1000 * max(np.max(v["actual"]) for v in traces.values())
    for col, (tier, z) in enumerate(traces.items()):
        for i in range(n):
            a = f.add_subplot(gs[i, col])
            a.set_ylim(0, ymax * 1.09)
            day_axis(a, d, i == n-1)
            y = 1e3 * z["actual"][:, i]
            color = COLORS[i % len(COLORS)]
            a.stairs(y, fill=True, alpha=.17, color=color)
            a.stairs(y, color=color, lw=1.3)
            a.yaxis.set_major_locator(ticker.MaxNLocator(nbins=2))
            if i == 0:
                a.set_title(tier_label(tier) + "   /   kW", loc="left", pad=9, size=11)
            if not col:
                a.text(-.21, .5, f"DC{i+1}", ha="left", va="center",
                       transform=a.transAxes, color=color, fontsize=10, weight="bold")
    save(f, d + "_power")


def plot_price(d, traces):
    title = local("节点结算电价与历史基价", "Nodal settlement prices and historical reference")
    sub = clock_caption(d)+local("上行为节点均价与基价，下行为各中心节点相对基价的差。相同序列会重合。",
                               "Node means and reference above, nodal premiums below. Identical series overlap.")
    f = canvas(d, title, sub)
    gs = f.add_gridspec(2, 2, left=.09, right=.968, top=.712, bottom=.12,
                        wspace=.23, hspace=.24, height_ratios=[1.2, 1.0])
    rows = [[], []]
    names = [local("各节点均价", "Mean price"), local("历史基价", "NSW1")]
    for col, (tier, z) in enumerate(traces.items()):
        a, b = (f.add_subplot(gs[i, col]) for i in [0, 1])
        day_axis(a, d, False)
        day_axis(b, d)
        a.set_title(tier_label(tier) + "    /    AUD/MWh", loc="left", size=10.5, pad=9)
        r = z["actual_rate"]
        rrp = z["rrp"].reshape(-1)
        a.stairs(r.mean(1), color=CYAN, baseline=None, label=names[0], lw=1.8)
        a.stairs(rrp, color=ORANGE, ls="--", baseline=None, label=names[1], lw=1.25)
        for i in range(r.shape[1]):
            b.stairs(r[:, i]-rrp, color=COLORS[i % len(COLORS)], baseline=None, label=f"DC{i+1}", lw=1.1)
        if col == 0:
            a.set_ylabel(local("结算价", "Level"))
            b.set_ylabel(local("节点价差", "Premium"))
        rows[0].append(a)
        rows[1].append(b)
    for row in rows:
        limits = [a.get_ylim() for a in row]
        low, high = min(v[0] for v in limits), max(v[1] for v in limits)
        for a in row:
            a.set_ylim(low, high)
            a.ticklabel_format(axis="y", useOffset=False, scilimits=(-4, 5))
    handles = [x for a in (rows[0][0], rows[1][0]) for x in a.get_legend_handles_labels()[0]]
    f.legend(handles, [h.get_label() for h in handles], loc="lower right", bbox_to_anchor=(.962,.888),
             ncol=len(handles), handletextpad=.4, columnspacing=.8, fontsize=8.8, handlelength=1.8)
    save(f, d + "_price")


def plot_capacity(d, traces, main):
    sub = main[main.method == "S4"]
    selected = sub[sub.tier == "medium"]
    mw = float(selected.F_MW.iloc[0])
    z = traces["medium"]
    title = local("共享线路计划与实时阻塞", "Shared-line schedules and blocking")
    subtitle = local(
        f"S4  ·  左图为全窗口种子 101 的第 {CAL_DAYS[d]+1} 至 {CAL_DAYS[d]+7} 日，中等档 F = {mw:.7f} MW。右图为全窗口五种子均值。",
        f"S4  /  Seed 101, days {CAL_DAYS[d]+1}–{CAL_DAYS[d]+7} at medium F = {mw:.7f} MW (left). Five-seed full-window means (right).")
    f = canvas(d, title, subtitle)
    a = f.add_axes([.072, .23, .47, .47])
    b = f.add_axes([.63, .23, .34, .47])
    day_axis(a, d)
    a.set_title(local("各中心合计功率   /   kW", "Total power   /   kW"), loc="left", size=11, pad=11)
    b.set_title(local("发生频率与实际受限时长   /   %", "Affected intervals and duration   /   %"),
                loc="left", size=11, pad=11)
    for key, label, color in [
        ("x", local("首次计划", "Submitted"), "#8A586C"),
        ("confirmed", local("确认计划", "Cleared"), "#37668E"),
        ("actual", local("实际用电", "Metered"), CYAN),
    ]:
        a.stairs(1e3 * z[key].sum(1), baseline=None, color=color, lw=1.35, label=label)
    a.axhline(1000*mw, ls="--", color=ORANGE, lw=1.4, label=local("共享容量", "Limit"))
    a.legend(loc="upper center", bbox_to_anchor=(.5, -.22), ncol=4, fontsize=8.9, columnspacing=.9,
             handletextpad=.43, handlelength=1.75)
    b.grid(axis="y")
    at = np.arange(3)
    tiers = list(TIERS)[1:]
    for k, (key, label, color) in enumerate([
        ("hit_pct", local("计划超限小时", "Plan > F"), "#8A586C"),
        ("blocked_pct", local("阻塞小时", "Blocked hours"), "#386D9C"),
        ("binding_pct", local("阻塞时长", "Duration"), CYAN),
    ]):
        grp = sub.groupby("tier")[key]
        b.bar(at + .258*(k-1), grp.mean().loc[tiers], .23, label=label, color=color, yerr=grp.std().loc[tiers],
              capsize=1.7, error_kw={"lw": .95, "ecolor": NAVY})
    b.set_xticks(at, [tier_label(ti) for ti in tiers])
    b.tick_params(length=0)
    b.legend(loc="upper center", bbox_to_anchor=(.49, -.22), ncol=3, fontsize=8.8, columnspacing=.78,
             handletextpad=.4, handlelength=1.2)
    f.text(.046, .031, local("阻塞小时统计出现过供电阻塞的小时。阻塞时长按实际事件持续时间积分。误差线为样本标准差。",
                            "Hours count any blocking. Duration integrates blocked time continuously. Bars show mean ± sample SD."),
           color=GRAY, size=9)
    save(f, d + "_capacity")


def plot_profit(d, center, main):
    title = local("经营利润与跨中心交易的影响", "Operating profit and compute trading")
    subtitle = local("全窗口五种子。左图为各方法每中心平均利润 ± 样本标准差，右图为中等档各中心配对利润差与 95% t 区间。",
                     "Full windows, five seeds. Left, per-center means ± sample SD. Right, paired differences and 95% t intervals at medium capacity.")
    f = canvas(d, title, subtitle)
    a = f.add_axes([.089, .214, .408, .49])
    b = f.add_axes([.606, .214, .343, .49])
    a.set_title(local("各供电档位   /   千 AUD", "All capacity levels   /   1,000 AUD"),
                loc="left", size=11, pad=11)
    b.set_title(local("开放交易的利润变化   /   S4 − S3，AUD", "Trading effect   /   S4 − S3 in AUD"),
                loc="left", size=11, pad=11)
    a.grid(axis="y")
    b.grid(axis="x")
    at = np.arange(4)
    for shift, m in zip(np.linspace(-.29, .29, len(METHODS)), METHODS):
        g = main[main.method == m].groupby("tier").profit
        a.errorbar(at + shift, g.mean().loc[list(TIERS)] / 1000, g.std().loc[list(TIERS)] / 1000,
                   label=m, color=METHOD_COLORS[m], fmt="o", ms=5, capsize=2.4, elinewidth=1.4)
    a.set_xticks(at, [tier_label(tier) for tier in TIERS])
    a.legend(loc="upper center", bbox_to_anchor=(.5, -.155), ncol=5, fontsize=9, handlelength=1.1,
             columnspacing=.96, handletextpad=.32)
    a.tick_params(length=0)
    b.tick_params(length=0)
    p = center[center.tier == "medium"].pivot(index=["seed", "dc"], columns="method", values="profit")
    delta = (p.S4 - p.S3).unstack("dc")
    b.axvline(0, lw=1.1, color=GRAY, ls="--")
    for i, column in enumerate(delta):
        vals = delta[column]
        dx = student_t.ppf(.975, len(vals)-1) * vals.std(ddof=1) / np.sqrt(len(vals))
        b.errorbar(vals.mean(), i, xerr=dx, fmt="o", color=CYAN if vals.mean() >= 0 else ORANGE,
                   ms=6.5, lw=1.95, capsize=4)
    b.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
    b.set_yticks(range(len(delta.columns)), [f"DC{c}" for c in delta.columns])
    b.set_ylim(len(delta.columns)-.50, -.5)
    b.margins(x=.15)
    f.text(.78, .081, local("虚线为利润差等于零", "Dashed line indicates no change"), color=GRAY, ha="center", size=9)
    save(f, d + "_profit")


def daily_plot(d, source):
    """All hours, including the calibration prefix and final drain period."""
    sub = source[source.method == "S4"]
    f = canvas(
        d, local("整个窗口的每日功率与价格变化", "Power and price over the full window"),
        local("S4  ·  每天先取 24 小时平均，再取五种子均值。阴影为容量校准期。末尾包含 48 小时清尾。",
              "S4  /  24-hour means averaged over five seeds. Shaded calibration prefix. Includes 48 drain hours."))
    axes = f.subplots(2, 1, sharex=True)
    f.subplots_adjust(left=.106, right=.962, top=.69, bottom=.15, hspace=.22)
    lines = []
    for idx, (tier, color) in enumerate(zip(TIERS, (GRAY, "#356AA2", CYAN, ORANGE))):
        data = []
        for seed in SEEDS:
            with np.load(R / d / tier / str(seed) / "S4/hourly.npz") as row:
                total = 1000 * row["actual"].sum(axis=1)
                spread = (row["actual_rate"] - row["rrp"].reshape(-1, 1)).mean(axis=1)
                actual_peak = sub.loc[(sub.tier == tier) & (sub.seed == seed), "dc_peak"].iat[0]
                np.testing.assert_allclose(total.max(), 1e3*actual_peak)
                data.append(np.stack((total, spread)).reshape(2, -1, 24).mean(axis=2))
        means = np.mean(data, axis=0)
        for j, a in enumerate(axes):
            line = a.stairs(means[j], baseline=None, color=color, lw=1.5, label=tier_label(tier))
            if j == 0:
                lines.append(line)
    duration = means.shape[1]
    for j, a in enumerate(axes):
        a.set_xlim(0, duration)
        a.axvspan(0, CAL_DAYS[d], color="#E3E9EE", alpha=.75, zorder=0)
        a.grid(axis="y")
        a.yaxis.set_major_locator(ticker.MaxNLocator(4))
        a.tick_params(length=0)
        a.set_ylabel([local("中心合计 kW", "DC total kW"),local("相对基价 AUD/MWh", "Premium AUD/MWh")][j],
                     fontsize=9, labelpad=8)
    axes[1].xaxis.set_major_locator(ticker.MaxNLocator(nbins=11, integer=True))
    axes[1].set_xlabel(local("自窗口起点累计天数", "Days elapsed"), size=9.5)
    f.legend(lines, [line.get_label() for line in lines], loc="upper center", ncol=4,
             bbox_to_anchor=(.5,.815), fontsize=9.5)
    save(f, d + "_daily")


def figures(main, centers):
    set_style()
    for d in DATA:
        source = main[main.dataset == d]
        center = centers[centers.dataset == d]
        traces = hour_samples(d)
        plot_network(d, center)
        plot_power(d, traces)
        plot_price(d, traces)
        plot_capacity(d, traces, source)
        plot_profit(d, center, source)
        daily_plot(d, source)


if __name__ == "__main__":
    results, operators = read("main"), read("centers")
    books(results, operators)
    figures(results, operators)
    print("Updated main_results.xlsx, center_results.xlsx and figures", ROOT)
