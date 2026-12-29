"""Readable companion to the raw CSVs. Every numeric cell is sourced from a saved run."""

import pandas as pd
from openpyxl import load_workbook

from .summary import KEYS, T


def make():
    file = T / "results.xlsx"
    names = [("Kestrel H100", "kestrel"), ("Alibaba A100", "alibaba")]
    with pd.ExcelWriter(file, engine="xlsxwriter") as writer:
        book = writer.book

        def style(color, bg, bold=False, size=10, **kw):
            return book.add_format(
                dict(
                    font_name="Arial",
                    font_color=color,
                    bg_color=bg,
                    bold=bold,
                    font_size=size,
                    valign="vcenter",
                    **kw,
                )
            )

        title = style("white", "#142F45", True, 15)
        section = style("white", "#136E75", True, 11)
        header = style("white", "#285675", True, text_wrap=True)
        note = style("#223A4A", "#F0F5F9", False, 10, text_wrap=True)
        std = style("#1A384C", "#FFFFFF")
        mark = style("#105550", "#D6F3E9", True)
        for name, d in names:
            w = book.add_worksheet(name)
            w.hide_gridlines(2)
            w.set_column(0, 0, 47)
            w.set_column(1, 5, 24)
            w.merge_range(0, 0, 0, 5, name + "   /   算电耦合市场回放", title)
            w.set_row(0, 36)
            w.merge_range(
                1,
                0,
                1,
                5,
                "异构需求 40 / 30 / 20 / 10，75% 目标负载。前两列用 AUD 和 AUD/按时交付 GPU·h。每个种子先取四中心平均利润，表中给出 5 个配对种子的均值 ± 样本标准差。",
                note,
            )
            w.set_row(1, 35)
            w.freeze_panes(2, 1)
            for ofs, k, t in [
                (3, "IEEE30", "IEEE 30   /   双边交易与电价反馈"),
                (12, "IEEE33", "IEEE 33   /   无交易，本地时移与网络博弈"),
                (21, "shared33", "共同 IEEE 33   /   双方均关闭交易，均获相同网络价格反馈"),
            ]:
                w.merge_range(ofs, 0, ofs, 5, t, section)
                w.set_row(ofs, 24)
                f = pd.read_csv(T / f"{d}_{k}.csv")
                w.write_row(ofs + 1, 0, f.columns.tolist(), header)
                w.set_row(ofs + 1, 34)
                for i, row in f.iterrows():
                    w.write_row(
                        ofs + 2 + i,
                        0,
                        row.tolist(),
                        mark if "NDANE" in row.iloc[0] or "S4" in row.iloc[0] else std,
                    )
                    w.set_row(ofs + 2 + i, 22)
            w.merge_range(
                26,
                0,
                26,
                5,
                "绿色标出研究对象。各区块的网络和权限不同，只在区块内比较。覆盖率按基准 GPU 小时加权。NDANE 与 Price-Taking 的相同输出已逐单核对。",
                note,
            )
            w.set_row(26, 32)
            w.set_landscape()
            w.fit_to_pages(1, 1)
        cent = pd.read_csv(T / "centers.csv")
        pooled = pd.read_csv("results/main.csv")
        replay = pd.read_csv(T / "replay.csv", dtype={"others": str})
        z = pd.read_csv(T / "paired_ci.csv")
        z = z[(z.shares == "B") & (z.target == 0.75)]
        cols = [
            "dataset",
            "ref",
            "alternative",
            "changed_place_mean",
            "changed_time_mean",
            "max_actual_rate_mean",
        ]
        cols += [
            f"delta_{v}_{s}"
            for v in ["profit", "cost", "coverage", "peak", "plan_over"]
            for s in ("mean", "lo", "hi")
        ]
        focus = lambda t: t[(t.shares == "B") & (t.target == 0.75)]
        items = [
            (
                "各中心",
                focus(cent)
                .groupby(["dataset", "method", "dc"])
                .mean(numeric_only=True)
                .drop(columns=["seed", "target"])
                .reset_index(),
            ),
            ("配对差与95%区间", z[cols]),
            ("逐种子", pd.read_csv(T / "per_seed.csv")),
            (
                "供需与归属",
                pooled.groupby(["dataset", "grid", "shares", "target", "method"])[
                    [
                        "capacity",
                        *KEYS,
                        "dc_peak",
                        "traded",
                        "migration",
                        "utilization",
                        "sla",
                        "max_loading",
                        "failed_days",
                    ]
                ]
                .mean()
                .reset_index(),
            ),
            ("全部主实验", pooled),
            ("全部中心记录", cent),
            ("对手回放", replay),
            ("合同上界", pd.read_csv(T / "upper_bound.csv")),
            ("压力测试", pd.read_csv(T / "scale.csv")),
            ("功率敏感性", pd.read_csv(T / "power.csv")),
            ("权重敏感性", pd.read_csv(T / "weights.csv")),
            ("集中QP校验", pd.read_csv(T / "qp_check.csv")),
        ]
        fmt = book.add_format({"num_format": "#,##0.000000;[Red](#,##0.000000);0"})
        for name, f in items:
            w = book.add_worksheet(name)
            w.hide_gridlines(2)
            w.freeze_panes(1, 2)
            w.write_row(0, 0, list(f), header)
            w.set_row(0, 32)
            for i, k in enumerate(f):
                width = max(len(k) + 3, 17)
                if f[k].dtype == "object":
                    width = max(width, min(50, f[k].astype(str).str.len().max() + 2))
                w.set_column(i, i, width, fmt if f[k].dtype.kind == "f" else None)
            for i, row in enumerate(f.itertuples(index=False, name=None)):
                w.write_row(i + 1, 0, ["NA" if pd.isna(v) else v for v in row])
            w.autofilter(0, 0, len(f), len(f.columns) - 1)
            w.set_zoom(85)
    w = load_workbook(file, read_only=True)
    assert len(w.sheetnames) == 14
    assert w["Kestrel H100"]["B9"].value == pd.read_csv(T / "kestrel_IEEE30.csv").iloc[3, 1]
    assert len(list(w["全部主实验"].rows)) == 1201
    w.close()


if __name__ == "__main__":
    make()
