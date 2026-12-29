"""Standalone LaTeX booklet. Individual fragments can be used in two-column papers."""
from pathlib import Path
import pandas as pd
from experiments.tables import LABEL

d=pd.read_csv('tables/paired_differences.csv',dtype={'opponents':str})
preamble=r"""\documentclass[10pt]{article}
\usepackage{graphicx,booktabs}
\setlength{\textwidth}{475pt}
\setlength{\textheight}{690pt}
\setlength{\oddsidemargin}{-3pt}
\setlength{\topmargin}{-45pt}
\setlength{\parindent}{0pt}
\setlength{\textfloatsep}{8pt}
\setlength{\intextsep}{10pt}
\renewcommand{\arraystretch}{1.1}
\begin{document}
"""
details={
    'alibaba':'14,514 single-worker, single-GPU Spot jobs. A100-SXM4-80GB only. Eight cards per center.',
    'kestrel':'9,868 completed single-node, single-GPU H100 jobs. January 2025 local cohort. 52 cards per center.',
    'seren':'207,378 completed GPU jobs with positive runtime. 52 cards per center. Kalos is replayed separately.',
    'kalos':'10,762 completed GPU jobs. Two cards per center. Large requests remain in the submission denominator.',
    'ali_mixed':'50,141 Spot jobs with integer GPU requests. Six GPU pools. This extension overlaps with the A100 cohort.'}
lines=[preamble]
for i,(name,title) in enumerate(LABEL.items(),1):
    row=d.query('trace==@name and metric=="Benefits" and scope=="DC0" and case=="medium" and opponents=="000"').iloc[0]
    lines.append(r'\textsf{GPU MARKETPLACE BASELINES \hfill MEDIUM PRESSURE}\par\medskip')
    lines.append(r'{\huge\bfseries '+title+r'}\par\smallskip')
    lines.append(details[name]+r'\par\medskip')
    lines.append(r'\textbf{DC0 strategy effect.} With three non-aggressive rivals and unchanged reverse Vickrey pricing, the paired change in benefits from switching to aggressive bidding is '+
                 f"{row['mean']:+,.0f}"+r' (95\% CI '+f"[{row.lo95:,.0f}, {row.hi95:,.0f}])."+r'\par')
    for part in ['main','fixed','system']:
        lines.append((Path('tables')/name/(part+'.tex')).read_text().replace('[t]','[!htbp]'))
    lines.append(r"""{\footnotesize\textbf{Reading the tables.} Tasks use all submissions. Market Share uses awards. Before Due and SLA Violation use accepted tasks. All rates are percentages. Ratio measures benefit per available Wh. The cooperative and fully aggressive scenarios share allocations but differ in settlement. All prices, penalties, deadlines and energy budgets are simulated.}\par\clearpage""")
lines.append(r'\end{document}')
Path('tables/selected.tex').write_text('\n'.join(lines)+'\n')
