"""Process-local extensions; shared and frozen sources are read-only."""
import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'packages'))
SOURCE = Path(os.environ.get('LCOT_SOURCE_ROOT', str(HERE/'source_snapshot')))
BENCH = Path(os.environ.get('LCOT_BENCH_ROOT', str(HERE/'bench_snapshot')))
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','LCOT_THREADS'):
    os.environ[key] = '1'
os.environ['LCOT_SOURCE_ROOT'] = str(SOURCE)
os.environ['LCOT_BENCH_ROOT'] = str(BENCH)
sys.path[:0] = [str(SOURCE/'standard_set'),str(BENCH)]
import env
sys.path[:0] = [str(HERE),str(HERE/'phase2'),str(SOURCE/'phase2')]
