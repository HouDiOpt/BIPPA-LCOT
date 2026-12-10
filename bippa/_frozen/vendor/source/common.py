import os,sys,json,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','LCOT_THREADS'):os.environ[name]='1'
os.environ.setdefault('LCOT_MEMORY_BYTES','28000000000')
os.environ.setdefault('LCOT_SOFT_GB','22')
sys.path.insert(0,str(ROOT/'vendor'))
def atomic(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))+'\n');tmp.replace(path)
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def verify(path):
    hashes=json.loads((path/'checksums.json').read_text())
    for name,h in hashes.items():
        if sha(path/name)!=h:raise ValueError('Frozen checksum mismatch: '+name)
    return hashes
