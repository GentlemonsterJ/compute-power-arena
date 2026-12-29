"""Export the two immutable hourly CSV tables as a Chinese workbook. Run after gather.py."""

from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import xlsxwriter as xl
from openpyxl import load_workbook
from xlsxwriter.utility import xl_col_to_name

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "逐轮博弈.xlsx"
C = json.loads((ROOT / "config.json").read_text())
TEST = C["hours"]
N = TEST + C["tail"]
METHOD = C["methods"]
WINS = {
    (d, o): ("Kestrel" if d == "kestrel" else "Alibaba") + str(o)
    for d, os in C["windows"].items()
    for o in os
}
COLORS = ["#265686", "#008879", "#C36A2C"]
NAVY, BLUE, GREEN, GRAY = "#102D45", "#265686", "#006B64", "#50687B"
LABELS = {
    "dataset": "数据集",
    "offset": "窗口起点 h",
    "seed": "种子",
    "method": "方法",
    "round": "时段号",
    "phase": "阶段",
    "dc": "中心 ID",
    "capacity": "GPU 张数",
    "arrivals": "签约到达｜单",
    "started": "开工｜单",
    "completed": "完成含迟交｜单",
    "ontime": "按时完成｜单",
    "failed": "硬终止｜单",
    "ref_h": "到达参考｜GPU·h",
    "ontime_h": "按时交付｜GPU·h",
    "trades": "委托成交｜单",
    "assigned_h": "落实的预计量｜GPU·h",
    "plan_trade_h": "计划交易｜GPU·h",
    "planned_shift_h": "计划推迟｜GPU·h",
    "deferred": "主动推迟｜单",
    "backlog": "期初待开工｜单",
    "running": "期初运行中｜单",
    "busy_h": "实际占用｜GPU·h",
    "util_pct": "利用率｜%",
    "expected_booked_h": "预计预留｜GPU·h",
    "expected_new_h": "预测新到｜GPU·h",
    "price": "结算均价｜AUD/MWh",
    "base_price": "外部基价｜AUD/MWh",
    "price_spread": "节点极差均值｜AUD/MWh",
    "peak_mw": "系统峰值｜MW",
    "dc_peak_mw": "中心合计峰值｜MW",
    "max_line_pct": "实际最高线载率｜%",
    "backup_mwh": "备用供电｜MWh",
    "plan_line_pct": "计划最高线载率｜%",
    "plan_over_pct": "计划越限率｜%",
    "pre_backup_max_pct": "备用前最高线载率｜%",
    "actual_over_pct": "实际越限率｜%",
    "energy_mwh": "中心合计用电｜MWh",
    "inner": "内层迭代｜次",
    "outer": "外层迭代｜次",
    "cycle": "两周期检测｜次",
    "solver_s": "求解耗时｜s",
    "gap": "交易量最大偏差｜GPU·h",
    "converged": "收敛标记",
    "revenue": "客户收入｜AUD",
    "sold": "承接收入｜AUD",
    "bought": "委托支出｜AUD",
    "fines": "罚金｜AUD",
    "transfer": "传输费｜AUD",
    "electricity": "电费｜AUD",
    "profit": "当期利润｜AUD",
    "cumulative_profit": "累计利润｜AUD",
    "sent": "委托｜单",
    "received": "承接｜单",
    "plan_buy_h": "计划买入｜GPU·h",
    "plan_sell_h": "计划卖出｜GPU·h",
    "assigned_buy_h": "委托预计量｜GPU·h",
    "assigned_sell_h": "承接预计量｜GPU·h",
    "power_mw": "实际均功率｜MW",
    "plan_mw": "计划功率｜MW",
    "decision_price": "决策电价｜AUD/MWh",
}


def text(h):
    return h.replace("｜", "\n")


def load():
    market, center = [
        pd.read_csv(ROOT / "results" / f"{k}.csv") for k in ("rounds", "centers")
    ]
    assert set(market.columns) | set(center.columns) == set(LABELS)
    key = ["dataset", "offset", "seed", "method", "round"]
    assert len(market) == 60 * N and len(center) == 4 * len(market)
    assert (
        not market.duplicated(key).any() and not center.duplicated(key + ["dc"]).any()
    )
    np.testing.assert_allclose(
        center.groupby(key).profit.sum(),
        market.set_index(key).profit.sort_index(),
        atol=1e-7,
    )
    values = []
    for (ds, o, s, m), a in market.groupby(key[:4], sort=False):
        assert a["round"].tolist() == list(range(1, N + 1))
        assert (a.phase == np.where(a["round"] <= TEST, "test", "tail")).all()
        k = a.arrivals.sum()
        assert a.completed.sum() + a.failed.sum() == k and a.converged.count() == TEST
        values.append(
            [
                WINS[ds, o],
                m,
                s,
                k,
                a.profit.sum() / 4,
                a.trades.sum(),
                100 * a.ontime.sum() / k,
                100 * a.ontime_h.sum() / a.ref_h.sum(),
                a.electricity.sum() / 4,
                a.fines.sum() / 4,
                TEST - a.converged.sum(),
                a.plan_over_pct.mean(),
            ]
        )
    detail = pd.DataFrame(
        values,
        columns="case method seed jobs avg trades ontime coverage bill fee fail over".split(),
    )
    flat = detail.groupby(["case", "method"], sort=False).mean().reset_index()
    flat["seed"] = detail.groupby(["case", "method"], sort=False).avg.std().to_numpy()
    return market, center, detail, flat


class Book:
    def __init__(self, b):
        self.b = b
        self.checks = {}
        self.dark = self.style(NAVY, "white", 15)
        self.section = self.style(GREEN, "white", 11)
        self.link = self.style("#D4EEEB", GREEN, 10, True)
        self.note = self.style("#EEF4FA", NAVY, 10, False, False)
        self.header = {
            c: self.style(c, "white", 10, True) for c in (NAVY, BLUE, GREEN, GRAY)
        }
        self.warn = b.add_format(
            {"bg_color": "#FFE5CD", "font_color": "#913402", "bold": True}
        )
        self.fmt = {
            k: self.b.add_format(
                {
                    "num_format": v,
                    "font_name": "Microsoft YaHei",
                    "font_size": 10,
                    "font_color": NAVY,
                    "valign": "vcenter",
                }
            )
            for k, v in {
                "text": "General",
                "int": "0",
                "price": "#,##0.00;[Red](#,##0.00);0.00",
                "small": "0.000000",
                "qty": "#,##0.0000;[Red](#,##0.0000);0.0000",
                "tiny": "0.00E+00",
                "pct": '0.00"%"',
            }.items()
        }

    def style(self, bg, fg, size, center=False, bold=True):
        return self.b.add_format(
            {
                "bg_color": bg,
                "font_color": fg,
                "font_name": "Microsoft YaHei",
                "font_size": size,
                "bold": bold,
                "text_wrap": True,
                "align": "center" if center else "left",
                "valign": "vcenter",
                "indent": 0 if center else 1,
            }
        )

    def add(self, title, color):
        w = self.b.add_worksheet(title)
        w.hide_gridlines(2)
        w.set_tab_color(color)
        w.set_landscape()
        w.fit_to_pages(1, 0)
        w.set_zoom(85)
        w.set_default_row(18)
        w.set_footer("&L算电市场  /  D 组&R&A  ·  &P / &N")
        return w

    def url(self, w, i, j, to, caption, r=1):
        w.write_url(i, j, "internal:'" + to + "'!A" + str(r), self.link, caption)

    def banner(self, w, row, end, txt, fmt=None, height=25):
        w.set_row(row, height)
        w.merge_range(row, 0, row, end, txt, fmt or self.note)

    def overview(self, df, main):
        w = self.add("总览" if main else "种子对照", NAVY)
        self.banner(
            w,
            0,
            13,
            "D 组   /   四中心算电博弈     ·     "
            + ("两套任务轨迹，四个测试周" if main else "逐种子结果与原始记录索引"),
            self.dark,
            34,
        )
        self.url(
            w,
            1,
            0,
            "种子对照" if main else "总览",
            "各种子明细" if main else "返回总览",
        )
        self.url(w, 1, 1, "利润曲线", "看利润曲线")
        w.merge_range(
            1,
            2,
            1,
            13,
            "单击右端的「市场」或「中心」跳转。"
            + (
                "下表为种子 101–105 的均值。标准差衡量同一周内的种子差异。"
                if main
                else "每行对应独立回放。明细表可按种子、方法、中心或阶段筛选。"
            ),
            self.note,
        )
        labels = [
            "数据与起点 h",
            "方法",
            "利润标准差\nAUD / 中心" if main else "种子",
            "到达\n单",
            "经营利润\nAUD / 中心",
            "委托成交\n单",
            "按时完成率\n按订单 %",
            "按时覆盖率\n按卡时 %",
            "电费\nAUD / 中心",
            "罚金\nAUD / 中心",
            "未收敛\n轮",
            "计划越限率\n%",
            "逐轮明细",
            "逐中心明细",
        ]
        w.set_row(2, 38)
        for j, v in enumerate(labels):
            w.write(2, j, v, self.header[NAVY if j < 3 else (GREEN if j < 8 else BLUE)])
            w.set_column(
                j, j, [17, 17, 15, 9, 16, 12, 14, 14, 15, 15, 11, 14, 12, 13][j]
            )
        for i, line in enumerate(df.itertuples(index=False, name=None), 3):
            name, m, s = line[:3]
            w.set_row(i, 22)
            for j, v in enumerate(line):
                key = (
                    "text"
                    if j < 2
                    else (
                        "int"
                        if j == 3 or (not main and j in (2, 5, 10))
                        else "pct" if j in (6, 7, 11) else "price"
                    )
                )
                w.write(i, j, v, self.fmt[key])
            path = METHOD.index(m) + len(METHOD) * (0 if main else C["seeds"].index(s))
            for col, key, a in [(12, "市场", 1), (13, "中心", 4)]:
                self.url(w, i, col, name + "_" + key, key, 4 + path * N * a)
        last = len(df) + 2
        w.conditional_format(
            3,
            7,
            last,
            7,
            {
                "type": "data_bar",
                "bar_color": "#61BDB0",
                "min_type": "num",
                "max_type": "num",
                "min_value": 0,
                "max_value": 100,
            },
        )
        w.conditional_format(
            3,
            10,
            last,
            10,
            {"type": "cell", "criteria": ">", "value": 0, "format": self.warn},
        )
        w.freeze_panes(3, 2)
        if not main:
            w.autofilter(2, 0, last, 13)
        if main:
            notes = [
                "如何读这 60 条回放路径",
                "时钟    ｜  每条路径有 168 个逐小时决策轮，每轮滚动预测 24 h，只执行首小时。时段 169–360 为 192 h 清尾，无新决策，计划和迭代字段留空。",
                "利润    ｜  上表汇总四中心 360 h 利润后除以 4。市场明细中的利润是四中心合计，中心明细按单个主体统计。累计值在每条路径起点归零。",
                "结算    ｜  签约时记收入，交付时支付内部委托费，超硬截止仅扣终止罚金。电费含清尾空载及预热遗留任务的实际耗电。预热合同不计客户收入与罚金。",
                "履约    ｜  按时完成率按单数，覆盖率按真实参考 GPU·h。分母均含未开工和失败订单。成交是确定委托，未必成功交付。时段内的完成可来自更早订单。",
                "对照    ｜  NDANE 与 P2P-Local 都只在本地排程。P2P-CSM 额外允许双边委托。方法差别包含可用动作的差异。三者均为批任务适配版本。",
                "风险    ｜  收敛标记 1 表示达到容差，0 表示未收敛，仍执行末次计划。计划越限率取 168 轮首小时、备用前的 37 条支路和供电接口，实际以备用出清后为准。",
                "数据    ｜  D 组对两套单卡作业分别打散到达时刻，保留 5 分钟至 24 小时的任务。起点为各自轨迹的相对小时。Alibaba 2160 的需求超出历史定容供给三倍。",
                "明细    ｜  市场均价是四个中心 15 分钟节点价的算术均值，电费按各计量段实际用电量结算。期初在途及用电含预热残留，开工与交付单数只计测试订单。",
                "来源    ｜  results/rounds.csv 与 results/centers.csv。按时完成计入交付时段。逐中心表按签约方记到达、履约与罚金，按执行方记开工、用电和承接收入。",
            ]
            for z, t in enumerate(notes, last + 2):
                self.banner(
                    w, z, 13, t, self.section if z == last + 2 else self.note, 26
                )

    def sheets(self, market, center):
        for (d, o), name in WINS.items():
            for level, df in [("市场", market), ("中心", center)]:
                block = df[(df.dataset == d) & (df.offset == o)]
                self.detail(name, level, block)
                print(name, level, len(block), flush=True)

    def detail(self, name, level, df):
        first = "method seed round phase dc profit cumulative_profit arrivals trades sent received completed ontime failed util_pct price electricity fines converged".split()
        order = [x for x in first if x in df] + [x for x in df if x not in first]
        df = df[order].copy()
        df.phase = df.phase.map({"test": "决策", "tail": "清尾"})
        title = name + "_" + level
        w = self.add(title, BLUE if level == "市场" else GREEN)
        self.url(w, 0, 0, "总览", "返回总览")
        self.url(w, 0, 1, "种子对照", "索引")
        w.merge_range(
            0,
            2,
            0,
            12,
            name
            + "   /   "
            + level
            + "逐小时记录    ·    1–168 决策    /    169–360 清尾",
            self.dark,
        )
        w.set_row(0, 32)
        self.banner(
            w,
            1,
            12,
            (
                "利润为四中心合计。收敛标记 0 的轮次保留末次结果。"
                if level == "市场"
                else "中心 ID 1–4 对应 DC1–DC4。签约方承担履约责任，执行方承担实际电费。"
            )
            + "   每种子每方法单独累计。列头可筛选，原始列名见批注。",
            self.note,
            24,
        )
        w.set_row(2, 40)
        for j, col in enumerate(order):
            h = LABELS[col]
            key = "int"
            if col in ["dataset", "method", "phase"]:
                key = "text"
            elif h.endswith("%"):
                key = "pct"
            elif h.endswith(("MW", "MWh", "｜s")) and not h.endswith("AUD/MWh"):
                key = "small"
            elif col == "gap":
                key = "tiny"
            elif h.endswith("AUD/MWh"):
                key = "price"
            elif h.endswith(("AUD", "GPU·h")):
                key = "qty"
            width = max(12, min(24, 2 * len(h.split("｜")[0]) + 4))
            if col == "method":
                width = 16
            if col in ("seed", "round", "phase", "dc"):
                width = 10
            w.set_column(j, j, width, self.fmt[key])
            w.write(
                2,
                j,
                text(h),
                self.header[
                    (
                        NAVY
                        if j < 5
                        else GREEN if "AUD" in h else BLUE if "GPU" in h else GRAY
                    )
                ],
            )
            w.write_comment(2, j, col)
        w.freeze_panes(3, 5 if level == "中心" else 4)
        w.autofilter(2, 0, len(df) + 2, len(order) - 1)
        w.repeat_rows(0, 2)
        if "converged" in order:
            idx = order.index("converged")
            cell = xl_col_to_name(idx) + "4"
            w.conditional_format(
                3,
                idx,
                len(df) + 2,
                idx,
                {
                    "type": "formula",
                    "criteria": f"=AND(ISNUMBER({cell}),{cell}=0)",
                    "format": self.warn,
                },
            )
        for i, row in enumerate(
            df.astype(object)
            .where(df.notna(), None)
            .itertuples(index=False, name=None),
            3,
        ):
            w.write_row(i, 0, row)
        self.checks[title] = (
            len(df) + 3,
            [text(LABELS[x]) for x in order],
            df.iloc[0].to_list(),
        )

    def curves(self, market):
        w = self.add("利润曲线", GREEN)
        self.url(w, 0, 0, "总览", "返回总览")
        w.merge_range(
            0,
            1,
            0,
            15,
            "逐小时累计经营利润    /    五个种子的四中心平均值，AUD / 中心",
            self.dark,
        )
        w.set_row(0, 34)
        self.banner(
            w,
            1,
            15,
            "时段 168 之后仅清尾。图线重叠表示结果接近。下方数据按方法列出，横轴为相对测试起点的时段号。",
            self.note,
        )
        w.set_column(0, 15, 13)
        w.freeze_panes(2, 1)
        chunks = []
        for i, ((ds, off), name) in enumerate(WINS.items()):
            a = market[(market.dataset == ds) & (market.offset == off)]
            block = (
                a.pivot_table(
                    index="round",
                    columns="method",
                    values="cumulative_profit",
                    aggfunc="mean",
                )[METHOD]
                / 4
            )
            chunks.append(block.to_numpy())
            chart = self.b.add_chart({"type": "line"})
            for k, m in enumerate(METHOD):
                col = 1 + 3 * i + k
                chart.add_series(
                    {
                        "name": m,
                        "categories": ["利润曲线", 39, 0, 38 + N, 0],
                        "categories_data": list(range(1, N + 1)),
                        "values_data": block[m].tolist(),
                        "values": ["利润曲线", 39, col, 38 + N, col],
                        "line": {
                            "color": COLORS[k],
                            "width": 1.75,
                            "dash_type": ["solid", "dash", "round_dot"][k],
                        },
                    }
                )
            chart.set_title({"name": name, "name_font": {"size": 13, "color": NAVY}})
            chart.set_x_axis(
                {"interval_unit": 48, "num_font": {"size": 9}, "label_position": "low"}
            )
            chart.set_y_axis(
                {
                    "num_format": "#,##0",
                    "num_font": {"size": 9},
                    "major_gridlines": {"visible": True, "line": {"color": "#E1EAF2"}},
                }
            )
            chart.set_legend({"position": "bottom", "font": {"size": 9}})
            chart.set_size({"width": 670, "height": 350})
            w.insert_chart(3 + i // 2 * 17, (i % 2) * 8, chart)
        w.write(37, 0, "窗口", self.section)
        for i, name in enumerate(WINS.values()):
            w.merge_range(37, 1 + i * 3, 37, 3 + i * 3, name, self.section)
        w.write_row(38, 0, ["时段号"] + METHOD * 4, self.header[NAVY])
        for i, row in enumerate(np.column_stack(chunks)):
            w.write(39 + i, 0, i + 1)
            w.write_row(39 + i, 1, row, self.fmt["price"])


def verify(checks):
    # Streaming openpyxl verifies dimensions, headers and a complete source row per detail sheet.
    wb = load_workbook(DEST, read_only=True, data_only=True)
    try:
        assert wb.sheetnames == ["总览", "种子对照", "利润曲线"] + list(checks)
        assert wb["种子对照"].max_row == 63 and wb["利润曲线"].max_row == N + 39
        for title, (n, header, src) in checks.items():
            ws = wb[title]
            assert ws.max_row == n and ws.max_column == len(header)
            h, d = list(ws.iter_rows(min_row=3, max_row=4, values_only=True))
            assert list(h) == header
            for v, z in zip(d, src):
                if isinstance(z, str):
                    assert v == z
                else:
                    np.testing.assert_allclose(v, z, atol=1e-10)
        print(
            "openpyxl PASS",
            len(wb.sheetnames),
            "sheets",
            sum(v[0] - 3 for v in checks.values()),
            "detail rows",
        )
    finally:
        wb.close()


if __name__ == "__main__":
    t0 = time.time()
    market, center, seeds, summary = load()
    with xl.Workbook(DEST, {"constant_memory": True, "strings_to_urls": False}) as book:
        b = Book(book)
        b.overview(summary, True)
        b.overview(seeds, False)
        b.curves(market)
        b.sheets(market, center)
    verify(b.checks)
    print(DEST, DEST.stat().st_size, "bytes", round(time.time() - t0, 1), "s")
