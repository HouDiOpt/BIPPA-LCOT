"""Fused CPU root, preserving bracket and FP64 acceptance."""
import ctypes,time
from pathlib import Path
import numpy as np
from native_library import load_native, root_deadline
LIB=None

def build():
    global LIB
    if LIB is not None:return
    src = Path(__file__).with_suffix('.cpp')
    LIB = load_native(
        src, 'lcot34-native', '', ['-ffp-contract=off', '-fPIC', '-shared'], key_length=20,
    )
    ptr=ctypes.POINTER(ctypes.c_double)
    LIB.roots34.argtypes=[ptr]*6+[ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_int,ptr,ctypes.POINTER(ctypes.c_int64)]
    LIB.roots34.restype=ctypes.c_int

def project(k,q,U,target,initial,axis,deadline):
    if time.monotonic()>=deadline:raise TimeoutError('Native root deadline')
    build();Q=np.ascontiguousarray(q if axis==1 else q.T);UU=np.ascontiguousarray(U if axis==1 else U.T)
    target=np.ascontiguousarray(target);initial=np.ascontiguousarray(initial)
    ratio=target/UU.sum(1);center=np.log(ratio)-np.log1p(-ratio)
    lo=np.ascontiguousarray(center-Q.max(1));hi=np.ascontiguousarray(center-Q.min(1));out=np.empty_like(target)
    count=ctypes.c_int64();ptr=ctypes.POINTER(ctypes.c_double)
    arrays=[a.ctypes.data_as(ptr) for a in (Q,UU,target,initial,lo,hi)]
    code=LIB.roots34(*arrays,*Q.shape,k.root_tol,root_deadline(deadline),int(k.cfg.get('root_forced34',True)),out.ctypes.data_as(ptr),ctypes.byref(count))
    k.root_steps+=count.value
    if code==-2:raise TimeoutError('Native root deadline')
    if code:raise RuntimeError('Native root failed at block row '+str(code-1))
    return out
