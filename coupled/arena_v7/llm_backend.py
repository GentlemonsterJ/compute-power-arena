"""Single GPU worker. Capture fixed-shape causal forward graphs by prompt length.
No probability rescaling, second-stage rule, hidden action labels or fallback bids.
"""
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import select
import signal
import socket
import sys
import time
from llm_client import LABELS, PROTOCOL, encode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'arena_qwen'))
from qmodel import Local, torch

WIDTHS = (256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096)


class BatchGraph:
    def __init__(self, local, width, n, labels):
        self.model = local.model
        self.pad = local.tok.pad_token_id
        self.n = n
        self.width = width
        dev = self.model.device
        self.tokens = torch.ones((n, width), device=dev, dtype=torch.long)
        self.end = torch.full((n,), width-1, device=dev, dtype=torch.long)
        self.rows = torch.arange(n, device=dev)
        self.labels = torch.tensor(labels, device=dev)
        with torch.inference_mode():
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._step()
            torch.cuda.current_stream().wait_stream(s)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=s):
                self.buf = self._step()
        print('captured', n, width, 'GPU', os.environ['CUDA_VISIBLE_DEVICES'], flush=True)

    def _step(self):
        h = self.model.model(input_ids=self.tokens, use_cache=False).last_hidden_state
        logits = self.model.lm_head(h[self.rows, self.end]).float()
        return torch.cat((logits.index_select(-1, self.labels),
                          logits.logsumexp(-1, keepdim=True)), dim=1)

    @torch.inference_mode()
    def evaluate(self, tokens):
        # All real tokens precede right padding. Causal attention cannot see suffixes.
        padded = tokens+[tokens[-1]]*(self.n-len(tokens))
        self.tokens.copy_(torch.tensor([row+[self.pad]*(self.width-len(row)) for row in padded]))
        self.end.copy_(torch.tensor([len(row)-1 for row in padded]))
        self.graph.replay()
        out = self.buf[:len(tokens)].cpu()
        if not torch.isfinite(out).all():
            raise RuntimeError("nonfinite model output")
        return out.tolist()


class Model(Local):
    def __init__(self, batch):
        super().__init__()
        self.engine = 'torch'
        if os.environ.get("V7_FLA_PATH"):
            sys.path.insert(0, os.environ["V7_FLA_PATH"])
            sys.modules.pop('fla', None)
            import fla
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule
            layers = [layer for layer in self.model.modules() if hasattr(layer, 'chunk_gated_delta_rule')]
            if len(layers) != 18:
                raise RuntimeError(f'expected 18 linear-attention layers, found {len(layers)}')
            for layer in layers:
                layer.chunk_gated_delta_rule = chunk_gated_delta_rule
            self.engine = 'fla-'+fla.__version__
            print('linear attention', self.engine, flush=True)
        self.batch = batch
        self.graphs = {}
        tokens = [self.tok.encode(a, add_special_tokens=False) for a in LABELS]
        if any(len(t) != 1 for t in tokens) or len(set(t[0] for t in tokens)) != len(tokens):
            raise ValueError("letter labels must each be a unique single token")
        self.labels = [t[0] for t in tokens]
        sample = self.tok.apply_chat_template([dict(role='user', content='V7MARKER')],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        self.prefix, self.suffix = sample.split('V7MARKER')
        print('label_tokens', self.labels, flush=True)

    def prepare(self, text):
        ids = self.tok.encode(self.prefix+text+self.suffix, add_special_tokens=False)
        if len(ids) > WIDTHS[-1]:
            raise ValueError(f'prompt length {len(ids)} exceeds {WIDTHS[-1]} tokens')
        return ids, next(w for w in WIDTHS if len(ids) <= w)

    def run(self, tokens, width):
        if width not in self.graphs:
            self.graphs[width] = BatchGraph(self, width, self.batch, self.labels)
        return self.graphs[width].evaluate(tokens)

    def smoke(self):
        prompts = ['What is 2+2? A) 4 B) 9. Respond with just the letter.',
                   'What is 2+2? A) 9 B) 4. Respond with just the letter.']
        rows = [self.prepare(x)[0] for x in prompts]
        values = self.run(rows, WIDTHS[0])
        for j, (text, logits) in enumerate(zip(prompts, values)):
            probability = 1/(1+math.exp(logits[1]-logits[0]))
            eager = self.score([text])[0][0]
            if int(logits[0] < logits[1]) != j or abs(probability-eager) > .03:
                raise RuntimeError(f'label check failed {probability} {eager} {j}')
            print('label-check', j, 'graph', probability, 'eager', eager, flush=True)


def result(logits, n, count, key):
    scores = logits[:n]
    m = max(scores)
    weights = [math.exp(s-m) for s in scores]
    z = sum(weights)
    ix = scores.index(m)
    return dict(index=ix, label=LABELS[ix], logits=scores,
                probabilities=[w/z for w in weights], top_probability=1/z,
                legal_mass=z*math.exp(m-logits[-1]), tokens=count,
                prompt_sha256=key, model='Qwen3.5-2B', protocol=PROTOCOL)


def reply(conn, obj):
    try:
        conn.sendall(encode(obj).encode()+b'\n')
    except (BrokenPipeError, ConnectionResetError, TimeoutError):
        pass
    finally:
        conn.close()


def serve(path, batch):
    if Path(os.environ['QWEN_MODEL']).resolve().name != 'Qwen3.5-2B':
        raise ValueError('unexpected model')
    model = Model(batch)
    model.smoke()
    cache = collections.OrderedDict()
    pending = collections.defaultdict(collections.deque)
    start = time.monotonic()
    calls = misses = batches = 0
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(path)
        listener.listen(512)
        print('READY', path, os.getpid(), 'batch', batch, flush=True)
        try:
            while True:
                deadline = time.monotonic()+.002
                while max(map(len,pending.values()), default=0) < batch:
                    delay = max(0.0,deadline-time.monotonic()) if pending else None
                    if not select.select([listener], [], [], delay)[0]:
                        break
                    conn, _ = listener.accept()
                    conn.settimeout(3)
                    try:
                        with conn.makefile('rb') as f:
                            obj = json.loads(f.readline(65536))
                        text, n = obj['text'], obj['n']
                        if obj.get('protocol') != PROTOCOL or not 2 <= n <= len(LABELS):
                            raise ValueError('protocol or choice count invalid')
                        key = hashlib.sha256(text.encode()).hexdigest()
                        calls += 1
                        if (key,n) in cache:
                            reply(conn, cache[key,n])
                            continue
                        ids, width = model.prepare(text)
                        if not pending:
                            deadline = time.monotonic()+.002
                        pending[width].append((conn, ids, n, key))
                    except Exception as e:
                        reply(conn, {'error':repr(e)})
                width = next(iter(pending))
                group = pending.pop(width)
                raw = model.run([row[1] for row in group], width)
                for (conn, ids, n, key), logits in zip(group, raw):
                    obj = result(logits, n, len(ids), key)
                    obj['engine'] = model.engine
                    if len(cache) >= 50000:
                        cache.popitem(last=False)
                    cache[key,n] = obj
                    reply(conn, obj)
                misses += len(group)
                batches += 1
                if batches % 100 == 0:
                    print('calls', calls, 'inferred', misses, 'batches', batches,
                          'elapsed', round(time.monotonic()-start, 3), flush=True)
        finally:
            Path(path).unlink(missing_ok=True)
            print('closed', calls, misses, batches, flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        serve(sys.argv[1], int(os.environ.get('V7_BATCH','4')))
    except KeyboardInterrupt:
        pass
