import os,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','LCOT_THREADS','JULIA_NUM_THREADS'):
    os.environ[k]='1'
os.environ['LCOT_ASSEMBLY_ESTIMATE_LIMIT']='500000000000'
os.environ['LCOT_MEMORY_BYTES']='500000000000'
sys.path.insert(0,str(HERE))

os.environ['LCOT_BENCH_ROOT']=str(HERE)
