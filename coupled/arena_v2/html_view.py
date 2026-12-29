"""Portable, printable copy of the Markdown with local charts embedded."""
from base64 import b64encode
from pathlib import Path
import markdown
import re

def publish(root:Path):
    def embed(m):
        path=root/m.group(1)
        return 'src="data:image/png;base64,'+b64encode(path.read_bytes()).decode('ascii')+'"'
    page=markdown.markdown((root/'REPORT.md').read_text(),extensions=['tables','sane_lists'])
    page=re.sub(r'src="(summary/[^"]+\.png)"',embed,page)
    page=page.replace('<table>','<div class="scroll"><table>').replace('</table>','</table></div>')
    assert page.count('data:image/png')==5 and '@@' not in page
    (root/'REPORT.html').write_text('''<!doctype html>
<html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Arena V2 · 四中心算电竞争实验</title>
<style>
body{margin:0;color:#1e3147;background:#f1f5f8;font:16px/1.76 "Noto Sans CJK SC","Microsoft YaHei",sans-serif}
main{max-width:1120px;background:white;margin:auto;padding:3vw 4vw}
h1,h2,h3{line-height:1.4;color:#113c54;break-after:avoid}h1{font-size:2em}
h2{border-top:3px solid #237e80;padding-top:1em;margin-top:2.2em}
strong{color:#006863}li{margin:0.6em 0}code{font-size:.92em;background:#f1f6f9;overflow-wrap:anywhere}
.scroll{overflow:auto}table{font-size:14px;border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{white-space:nowrap;border-bottom:1px solid #dae4eb;padding:.52em .65em;text-align:right}
td:first-child,th:first-child{text-align:left}th{color:white;background:#174158}
tr:nth-child(even){background:#f1f7f9}img{display:block;margin:1.6em auto;max-width:100%;height:auto}
@media print{body{background:#fff;font-size:11pt}main{padding:0}.scroll{overflow:visible}td,th{font-size:7pt;padding:3pt;white-space:normal}th{color:#113c54}img,tr{break-inside:avoid}}
</style><main>'''+page+'</main></html>')
