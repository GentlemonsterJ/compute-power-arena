from run import paths,ROOT,folder,checksum
import json,shutil
out=ROOT/'results'
out.mkdir(exist_ok=True)
def gather():
    for name,n in (('rounds',360),('centers',1440)):
        count=0
        with (out/f'{name}.csv').open('wb') as w:
            for i,t in enumerate(paths()):
                f=folder(ROOT/'runs',t)
                info=json.loads((f/'done.json').read_text())
                assert info['rounds']==168 and info['hash']==checksum(t)
                with (f/f'{name}.csv').open('rb') as r:
                    if not i:
                        h=r.readline()
                        w.write(h)
                    else:assert r.readline()==h
                    block=r.read()
                    assert block.count(b'\n')==n
                    w.write(block)
                    count+=n
        print(name,count)
if __name__=='__main__':gather()
