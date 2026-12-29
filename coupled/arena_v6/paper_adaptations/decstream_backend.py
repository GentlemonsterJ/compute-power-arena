"""Launch from arena_qwen/env.sh. Local Unix socket, no model or prompt downloads."""
import json
import os
from pathlib import Path
import signal
import socketserver
import sys
from time import perf_counter

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"arena_qwen"))


def main():
    from qscore import Graph
    path=Path(os.environ["DECSTREAM_SOCKET"])
    if path.exists():
        raise FileExistsError(path)
    os.umask(0o077)
    if Path(os.environ['QWEN_MODEL']).resolve().name!='Qwen3.5-2B':
        raise ValueError('expected local Qwen3.5-2B')
    model=Graph(n=2,width=192)
    check=['What is 2+2? A) 4 B) 9. Respond with just the letter.', 'What is 2+2? A) 9 B) 4. Respond with just the letter.']
    raw=model.prob(check)
    if (raw[0]['zA']-raw[0]['zB'])-(raw[1]['zA']-raw[1]['zB'])<4.4:
        raise ValueError(f'failed label calibration {raw}')
    for text, value in zip(check,raw):
        if abs(model.score([text])[0][0]-value['pA'])>.02:
            raise ValueError('A/B scoring failed forward comparison')
    print("passed label tests",raw,flush=True)
    cache={}
    class Handler(socketserver.StreamRequestHandler):
        calls=0
        def handle(self):
            try:
                self.request.settimeout(30)
                texts=json.loads(self.rfile.readline(8192))
                if not isinstance(texts,list) or len(texts)!=2 or not all(isinstance(t,str) for t in texts):
                    raise ValueError('expected paired prompts')
                key=tuple(texts)
                if key not in cache:
                    cache[key]=model.prob(texts)
                ans=dict(scores=cache[key],model='Qwen3.5-2B')
                Handler.calls+=1
                if Handler.calls%500==0:
                    print('queries',Handler.calls,'distinct',len(cache),'elapsed',round(perf_counter()-start,2),flush=True)
            except Exception as ex:
                ans=dict(error=repr(ex))
            self.wfile.write(json.dumps(ans).encode()+b'\n')
    class Server(socketserver.UnixStreamServer):
        request_queue_size=128
    with Server(str(path),Handler) as server:
        def stop(*_):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM,stop)
        start=perf_counter()
        print('ready',path,os.getpid(),flush=True)
        try: server.serve_forever()
        except KeyboardInterrupt: pass
        finally:
            path.unlink(missing_ok=True)
            print('closed',Handler.calls,'unique',len(cache),flush=True)

if __name__=='__main__':
    main()
