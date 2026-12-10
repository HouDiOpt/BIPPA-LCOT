"""read-only imports and authoritative evaluator."""
import os
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
R = Path(os.environ.get('LCOT_SOURCE_ROOT', str(D.parent)))
BENCH = Path(os.environ.get('LCOT_BENCH_ROOT', str(D.parents[2] / 'bench')))
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'LCOT_THREADS'):
    os.environ[name] = '1'
sys.path.insert(0, str(R))
from common import atomic, sha
# Resolve the benchmark schema within this snapshot.
sys.path.insert(0, str(BENCH))
from lcot_bench.model import load
import lcot_bench.evaluate as evaluator_module
from lcot_bench.evaluate import evaluate as frozen_evaluate
import capacity_evaluation.capacity

def common_evaluate(pb,p,alpha,beta,w,z=None,lambdas=None,reference=None,block_size=128,tol=1e-9):
    out=frozen_evaluate(pb,p,alpha,beta,w,z,lambdas,reference,block_size,tol)
    if pb.cap_product:
        import numpy as np
        from lcot_bench.model import dense
        count=0
        for start in range(0,len(pb.a),block_size):
            stop=min(start+block_size,len(pb.a))
            U=pb.cap_product*pb.a[start:stop,None]*pb.b
            count+=int(np.count_nonzero(np.abs(dense(p[start:stop])/U-1)<=1e-7))
        out['scale_aware_saturated_bounds']=count
        out['scale_aware_activity_tolerance']=1e-7
    return out

# Add activity reporting without changing any frozen eta or KKT computation.
evaluator_module.evaluate=common_evaluate
sys.path.insert(0, str(D))

def evaluate(pb, point, reference=None):
    return common_evaluate(pb, point['P'], point['alpha'], point['beta'],
                           point['w'], point['z'], point['lambdas'],
                           reference=reference, block_size=128)
