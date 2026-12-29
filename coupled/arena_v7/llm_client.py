"""V7 public-view-only decision API. The server never imports the environment."""
import hashlib
import json
import math
import os
import socket
import string
from pathlib import Path

DEFAULT_SOCKET = str(Path.home() / '.cache/compute-power-arena/choose.sock')
LABELS = string.ascii_uppercase[:15]
PROTOCOL = "qwen-choice-v7.1"


def _plain(x):
    if hasattr(x, 'item'):
        return x.item()
    raise TypeError(f"Non-JSON input: {type(x)}")


def encode(x):
    return json.dumps(x, ensure_ascii=False, separators=(',', ':'), sort_keys=True,
                      allow_nan=False, default=_plain)


def prompt(stage, state, options):
    if not isinstance(stage, str) or not stage:
        raise ValueError("stage must be a nonempty string")
    if not isinstance(state, dict) or not 2 <= len(options) <= len(LABELS):
        raise ValueError("expected visible state and 2 to 15 legal actions")
    if len(set(map(encode, options))) != len(options):
        raise ValueError("duplicate choices")
    actions = ' '.join(f'{letter}={encode(a)}' for letter, a in zip(LABELS, options))
    intro = ("You run a GPU data center. Maximize your long-run net profit in AUD. "
             "In a sealed reverse auction the lowest acceptable bid wins its own price. "
             "Balance winning, energy, capacity and late-delivery risk. ")
    if stage == "public_price":
        intro += "Choose a public bid in AUD/GPU-hour. "
        if 'obs' in state and 'slot' in state:
            intro += ("obs order: runtime/24,reserve/24,bill_h/24,cpu_fraction,due/48,hard/72,"
                      "late_rate,termination,free_gpu,free_cpu,demand,price/200,kW,sin_hour,"
                      "cos_hour,break_even,retained,roster_size/4; for each rival by ID: "
                      "entry_rate,win_rate,mean_winning_bid,present. "
                      "slot: wait/24,slack/48,break_even,retained,busy,pass. ")
    return (intro + f"Decision: {stage}. Visible state: {encode(state)}\n"
            f"Legal actions: {actions}\nReply with only the letter.")


def choose(stage: str, state: dict, options: list) -> dict:
    text = prompt(stage, state, options)
    digest = hashlib.sha256(text.encode()).hexdigest()
    path = os.environ.get('V7_SOCKET', DEFAULT_SOCKET)
    if int(digest[:2], 16) % 2 and Path(path+'.1').is_socket():
        path += '.1'
    payload = encode({'text': text, 'n': len(options), 'protocol': PROTOCOL}).encode()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(float(os.getenv('V7_TIMEOUT', '240')))
        s.connect(path)
        s.sendall(payload+b'\n')
        with s.makefile('rb') as f:
            response = json.loads(f.readline(32768))
    if 'error' in response:
        raise RuntimeError(response['error'])
    if (response.get('prompt_sha256') != digest or len(response['logits']) != len(options)
            or not all(map(math.isfinite,response['logits']))
            or response['index'] != max(range(len(options)), key=response['logits'].__getitem__)):
        raise RuntimeError('Qwen response failed integrity checks')
    return response
