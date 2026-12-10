"""Full FP32 implicit marginal sweeps with retained FP64 outer coordinates.

Float32 root tolerance is 3e-6 relative to each marginal. The caller always
uses FP64 inner residuals and full original-model FP64 KKT acceptance.
"""
import re
import time
import numpy as np
from implicit import PARAMS, NAMES, DEVICE, arguments
from gpu import SOURCE

_kernels = {}


def project(k, state, target, axis, initial, deadline):
    import cupy as cp
    if time.monotonic() >= deadline:
        raise TimeoutError('FP32 projection deadline')
    size = k.m if axis == 1 else k.n
    nin = k.n if axis == 1 else k.m
    count = (nin+255)//256
    if count not in _kernels:
        source = re.sub(r'\bn\b', 'nin', SOURCE)
        source = source.replace('const double* Q,', PARAMS+',int axis,')
        source = source.replace('double cap,double othersum', 'double othersum')
        source = source.replace('double x=Q[(long)i*nin+j];',
            'double unused;double x=implicit_q(axis==1?i:j,axis==1?j:i,&unused,'+NAMES+');')
        source = (DEVICE+source.replace('MAXITEMS', str(count))).replace('double', 'float')
        source = source.replace('1.e300', '1.e30f').replace('1.e-300', '1.e-30f')
        # Keep the bracketed root algorithm, using native single-precision math.
        for func in ('exp', 'log', 'log1p', 'fabs', 'fmax', 'fmin'):
            source = re.sub(r'\b'+func+r'\(', func+'f(', source)
        _kernels[count] = cp.RawKernel(source, 'project', options=('--std=c++11',))
    args = list(arguments(k, state))
    if not hasattr(k, 'fp32cache30'):
        k.fp32cache30 = {}
    # Cache immutable cost/marginal/anchor inputs; la/lb are fresh each sweep.
    for i, value in enumerate(args):
        if isinstance(value, cp.ndarray) and value.dtype == cp.float64:
            if i in (3, 4, 5):
                args[i] = value.astype(cp.float32)
            else:
                key = (i, value.data.ptr)
                if key not in k.fp32cache30:
                    k.fp32cache30[key] = value.astype(cp.float32)
                args[i] = k.fp32cache30[key]
        elif isinstance(value, np.float64):
            args[i] = np.float32(value)
    inp = k.b if axis == 1 else k.a
    out = k.a if axis == 1 else k.b
    answer = cp.empty(size, dtype=cp.float32)
    failed = cp.zeros(1, dtype=cp.int32)
    _kernels[count]((size,), (256,), tuple(args)+(np.int32(axis),
        out.astype(cp.float32), inp.astype(cp.float32),
        cp.log(out).astype(cp.float32), cp.log(inp).astype(cp.float32), initial.astype(cp.float32),
        np.float32(k.pb.b.sum() if axis == 1 else k.pb.a.sum()), np.int32(nin),
        np.float32(3e-6), answer, failed))
    # A failure is retained for final validation; FP64 residual still controls.
    k.fp32_failed30 = failed if not hasattr(k, 'fp32_failed30') else cp.maximum(k.fp32_failed30, failed)
    return answer.astype(cp.float64)
