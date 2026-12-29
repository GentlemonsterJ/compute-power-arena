import json
from pathlib import Path
from copy import deepcopy
ROOT=Path(__file__).resolve().parent
def stages():
    base=json.loads((ROOT/'config.json').read_text())
    out={}
    for name,parent,overrides in json.loads((ROOT/'stages.json').read_text()):
        c=deepcopy(out[parent] if parent else base)
        c.update(overrides,arm=name,parent=parent)
        c['transfer_per_gb']=[x*c['fee_factor'] for x in base['transfer_per_gb']]
        c['auction_cost']=base['auction_cost']*c['auction_factor']
        c['protect_promises']=c['booking_mode']!='soft'
        out[name]=c
    return out
