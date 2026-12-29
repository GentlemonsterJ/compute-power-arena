"""Install the two verified MAHRL modules from a user-provided checkout, without executing it."""
import argparse
import hashlib
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parents[1] / 'coupled/arena_v6/paper_adaptations'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('checkout', type=Path, help='Local directory containing model/actor.py and model/critic.py')
args = parser.parse_args()
manifest = {p: h for h, p in (line.split() for line in (HERE/'sources/MAHRL.sha256').read_text().splitlines())}
items = []
for name in ['model/actor.py', 'model/critic.py']:
    origin = args.checkout / name
    rel = 'sources/mahrl/' + name
    dest = HERE / rel
    for path in ([origin, dest] if dest.exists() else [origin]):
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != manifest[rel]:
            raise SystemExit(f'Unexpected MAHRL file: {path}. No files installed.')
    items.append((origin, dest))
for src, dst in items:
    dst.parent.mkdir(exist_ok=True, parents=True)
    if not dst.exists():
        shutil.copyfile(src, dst)
    print('Verified', dst.name)
