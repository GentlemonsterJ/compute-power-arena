"""Fetch pinned inputs without replacing local files. Optional Zenodo download."""
import argparse, hashlib, subprocess
from pathlib import Path

GIT='https://gitlab.irit.fr/sepia-pub/open-science/cooperative-vs-non-cooperative-marketplace.git'
PIN='3f5c87fdabfbd8c80290247f893946c7092e7aa1'
ALI='https://raw.githubusercontent.com/alibaba/clusterdata/3858992ca41bf92082e6d6522ddf0bebd14e838b/cluster-trace-v2026-spot-gpu/'
ACME='https://huggingface.co/datasets/Qinghao/AcmeTrace/resolve/a484f7763a7812fc72eb49b8ba865b12fe7638e1/data/job_trace/'
PDF='https://link.springer.com/content/pdf/10.1007/s10586-025-05300-5.pdf'
KESTREL='https://data.nlr.gov/system/files/302/1773544299-esif.hpc.kestrel.job-anon.zip'
CHECKS={s.split()[1]:s.split()[0] for s in Path('configs/sha256.txt').read_text().splitlines()}
ZEN={'Analysis.zip':'4bae72b1bd0a4ee659ed889c2dd17346','scripts.tar.xz':'0e9f3490ec611e52376ceacfd449354a',
     'XPs.tar.xz':'b000509f44467e2cd07d069dfccccd3a'}

def download(file,url,digest):
    path=Path(file)
    path.parent.mkdir(exist_ok=True,parents=True)
    new=not path.exists()
    tmp=path.with_suffix(path.suffix+'.part') if new else path
    try:
        if new:
            subprocess.run(['curl','--max-time','1200','--retry','2','-fsSL',url,'-o',tmp],check=True)
        with tmp.open('rb') as f:
            got=hashlib.file_digest(f,'sha256' if len(digest)==64 else 'md5').hexdigest()
        if got!=digest: raise ValueError(f'{path}: expected {digest}, got {got}')
        if new: tmp.rename(path)
        print('verified',path)
    finally:
        if new: tmp.unlink(missing_ok=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--zenodo',action='store_true')
    a=p.parse_args()
    repo=Path('original/gitlab')
    if not repo.exists():
        subprocess.run(['git','clone',GIT,repo],check=True)
        subprocess.run(['git','-C',repo,'checkout',PIN],check=True)
    if subprocess.check_output(['git','-C',repo,'rev-parse','HEAD'],text=True).strip()!=PIN:
        raise RuntimeError('Original repo differs from pin. Existing checkout preserved.')
    for path,digest in CHECKS.items():
        file=Path(path).name
        if 'Kestrel' in file and not Path(path).is_file():
            download('data/raw/kestrel.zip',KESTREL,'8f1d3be1cbe6345ef45e658a783c2aa0')
            continue
        url=PDF if file=='paper.pdf' else (ACME if file.startswith('trace_') else ALI)+file
        download(path,url,digest)
    if not Path('original/paper.txt').exists():
        import pypdf
        pages=pypdf.PdfReader('original/paper.pdf').pages
        Path('original/paper.txt').write_text('\n'.join('PAGE '+str(i+1)+'\n'+p.extract_text(extraction_mode='layout') for i,p in enumerate(pages)))
    if a.zenodo:
        for file,checksum in ZEN.items():
            try:
                download('original/'+file,f'https://zenodo.org/records/15166838/files/{file}?download=1',checksum)
            except subprocess.CalledProcessError as err: print(err)
if __name__=='__main__':main()
