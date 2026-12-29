"""Audit Git index contents only. Never print matches or untracked data."""
import csv
import json
from pathlib import Path
import re
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
staged = subprocess.check_output(['git','ls-files','-s','-z'], cwd=root).decode('utf-8')
paths = {}
for entry in staged.rstrip('\0').split('\0'):
    meta, name = entry.split('\t',1)
    mode, sha, stage = meta.split()
    assert stage == '0' and mode in ('100644','100755'), name
    paths[name] = sha
rules = [
    r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----',
    r'\b(?:gh[pousr]_|github_pat_|sk-|hf_)[a-zA-Z0-9_-]{20,}',
    r'AKIA[0-9A-Z]{16}', r'https?://[^\s/@:]+:[^\s/@]+@',
    r'(?i)(?:api[_-]?key|password|access[_-]?token)\s*[:=]\s*[\"\'][^\s\"\']{8,}',
    r'/(?:inspire|workspace|mnt/data|home)/[\w.-]+/',
]
sensitive = re.compile('|'.join('(?:'+x.replace('(?i)','')+')' for x in rules), re.I)
deny = re.compile(r'(^|/)(\.env|\.ssh|.*\.pem|data/raw|original|runs|.cache|__pycache__|sources/mahrl/|.*\.(?:zip|parquet|so|ckpt|safetensors|pkl|pt|pdf|log|xlsx))($|/)')
bad = []
proc = subprocess.Popen(['git','cat-file','--batch'], cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
for name, sha in paths.items():
    proc.stdin.write((sha+'\n').encode())
    proc.stdin.flush()
    size = int(proc.stdout.readline().split()[2])
    raw = proc.stdout.read(size)
    assert proc.stdout.read(1)==b'\n'
    if (deny.search(name) and name != 'results/original/paper_comparison.csv') or size > 2_000_000:
        bad.append((name,'path or size'))
    if name.endswith('.png'):
        assert raw.startswith(b'\x89PNG\r\n\x1a\n')
        continue
    text = raw.decode('utf-8')
    if sensitive.search(text):
        bad.append((name, 'credential or host-path pattern'))
    if name.endswith('.csv'):
        hdr = next(csv.reader(text.splitlines()[:1]))
        if {'job_id','sample_no','job_name','organization','user_id'}.intersection(hdr):
            bad.append((name, 'raw identifiers'))
    if name.endswith('.json'):
        json.loads(text)
    if name.endswith('.py'):
        compile(text, name, 'exec')
    if name.endswith('.md'):
        for link in re.findall(r'\]\((?!https?://|#)([^)]+)\)',text):
            path = (root/Path(name).parent/link.split('#')[0]).resolve().relative_to(root).as_posix()
            if path not in paths and not any(p.startswith(path+'/') for p in paths):
                bad.append((name, 'missing link '+link))
proc.stdin.close()
assert proc.wait()==0
if bad:
    for finding in bad:print(*finding, file=sys.stderr)
    sys.exit(1)
print('Index check passed:', len(paths), 'files. Review new sources and permissions manually before publishing.')
