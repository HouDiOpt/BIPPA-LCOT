"""Portable private numerical dependencies; no upstream file is modified."""
import os,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
VENDOR=HERE/'vendor'
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','LCOT_THREADS'):
    os.environ[key]='1'
os.environ['LCOT_SOURCE_ROOT']=str(VENDOR/'source')
os.environ['LCOT_BENCH_ROOT']=str(VENDOR/'bench')
os.environ['LCOT_PHASE2_ROOT']=str(VENDOR/'deps/phase2')
sys.path.insert(0,str(VENDOR/'deps'))
import dependency_paths
import constraint_support as ext
sys.path[:0]=[str(HERE),str(VENDOR/'grid'),str(VENDOR/'deps/phase2'),str(VENDOR)]
from env import atomic,sha,load
sys.path.append(str(VENDOR/'grid/imports'))
VECTOR=ext.install_vector()
