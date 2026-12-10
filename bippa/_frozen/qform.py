"""Q-form Phase-I kernels for the bound-only product route (U = cap*a*b^T, no side rows).

CPU KKT statistics, which follow cheap.observe's 12-column layout.

install_cpu(en): fused C++ marginal roots and statistics that read only C (or a
  cached C^T) and vectors; U and log U are never formed. Same roots as the frozen
  CPU kernel in other coordinates, hence the same iterates up to rounding.
mixed_project: GPU mixed-precision projection. The argument is formed in FP64
  (one C read) and shifted by the warm start, so the FP32 part is O(1); the
  sigmoid is FP32 and all sums are FP64. It replaces the frozen FP32 kernel and
  is used above the mixed floor (phase1.MIXED_FLOOR).
"""
import ctypes, time, types
from pathlib import Path
import numpy as np
from native_library import load_native, root_deadline

_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        src = Path(__file__).with_name('qform_roots.cpp')
        _LIB = load_native(src, 'lcot34-native', 'qform', ['-ffp-contract=off', '-fPIC', '-shared'])
        d = ctypes.POINTER(ctypes.c_double)
        I, F = ctypes.c_int, ctypes.c_double
        _LIB.qroots.argtypes = [d, I, I, d, d, F, d, d, d, F, F, d, d, F, F, d, ctypes.POINTER(ctypes.c_int64)]
        _LIB.qroots.restype = I
        _LIB.qstats.argtypes = [d, I, I, d, d, F, d, d, d, d, F, d, d]
        _LIB.qkkt.argtypes = [d, I, I, d, d, F, d, d, d, d, F, d, d, F, d, d]
    return _LIB


def build():
    _lib()


def _p(x):
    return x.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def install_cpu(en):
    k = en.k
    if not (k.finite and not k.rows and not k.gpu):
        return False
    lib = _lib(); C = np.ascontiguousarray(k.C)
    try:                                                    # blocked transpose (same values), shared with simd_p1
        import simd_p1
        if not simd_p1.enabled(): raise ImportError
        CT = np.empty((C.shape[1], C.shape[0])); simd_p1.lib().vtranspose(simd_p1._p(C), ctypes.c_int(C.shape[0]), ctypes.c_int(C.shape[1]), simd_p1._p(CT))
    except ImportError: CT = np.ascontiguousarray(k.C.T)
    k.qform_CT = CT
    a = np.ascontiguousarray(k.a); b = np.ascontiguousarray(k.b)
    ga = np.log(k.capacity) + np.log(a); gb = np.log(k.capacity) + np.log(b)
    la_, lb_ = np.log(a), np.log(b)  # ga + lb_ = log U
    original_project, original_stats = k.project, k.stats
    k.qform_counts = dict(project=0, fallback=0)

    def project(self, state, target, axis, initial, deadline):
        if state.anchor is not None or state.sw:
            k.qform_counts['fallback'] += 1
            return original_project(state, target, axis, initial, deadline)
        k.qform_counts['project'] += 1
        la = np.ascontiguousarray(state.la, dtype=float); lb = np.ascontiguousarray(state.lb, dtype=float)
        if axis == 1:
            M, lout, lin, gout, gin, win = C, la, lb, ga, lb_, b
        else:
            M, lout, lin, gout, gin, win = CT, lb, la, gb, la_, a
        out = np.empty(M.shape[0]); cnt = ctypes.c_int64()
        initial = np.ascontiguousarray(initial, dtype=float); target = np.ascontiguousarray(target, dtype=float)
        code = lib.qroots(_p(M), M.shape[0], M.shape[1], _p(lout), _p(lin), float(state.T), _p(gout), _p(gin),
                          _p(win), float(win.sum()), float(k.capacity), _p(target), _p(initial), k.root_tol,
                          root_deadline(deadline), _p(out), ctypes.byref(cnt))
        k.root_steps += cnt.value
        if code == -2:
            raise TimeoutError('Q-form root deadline')
        if code:
            raise RuntimeError('Q-form root failed at row ' + str(code - 1))
        return out

    def stats(self, state, moments=False):
        if state.anchor is not None or state.sw or moments:
            return original_stats(state, moments)
        r = np.empty(k.m); c = np.empty(k.n)
        lib.qstats(_p(C), k.m, k.n, _p(np.ascontiguousarray(state.la, dtype=float)), _p(np.ascontiguousarray(state.lb, dtype=float)),
                   float(state.T), _p(ga), _p(lb_), _p(a), _p(b), float(k.capacity), _p(r), _p(c))
        return r, c, [], np.zeros(k.n), np.zeros(())

    def kkt(state, aa, bb, scale):
        """Per-row statistics and column sums for cheap.observe (side=0)."""
        if state.anchor is not None or state.sw:
            return None
        st = np.empty((k.m, 12)); col = np.empty(k.n)
        lib.qkkt(_p(C), k.m, k.n, _p(np.ascontiguousarray(state.la, dtype=float)), _p(np.ascontiguousarray(state.lb, dtype=float)),
                 float(state.T), _p(ga), _p(lb_), _p(a), _p(b), float(k.capacity),
                 _p(np.ascontiguousarray(aa, dtype=float)), _p(np.ascontiguousarray(bb, dtype=float)), float(scale), _p(st), _p(col))
        return st, col

    k.project = types.MethodType(project, k); k.stats = types.MethodType(stats, k); k.qform_kkt = kkt
    return True


MIXED = r'''
extern "C" __global__ void project(PARAMS,int axis,const double* massout,const double* massin,
 const double* logout,const double* login,const double* hint,double othersum,int nin,double tol,
 double* answer,int* failed){
 int i=blockIdx.x,t=threadIdx.x;float z[MAXITEMS];
 __shared__ double buf[2][256];__shared__ double v,lo,hi,h0;__shared__ int done;
 double lc=log(cap)+logout[i],hi_=-1.e300,lo_=1.e300,hint_i=hint[i];int count=0;
 for(int j=t;j<nin;j+=256){double unused;
  double x=implicit_q(axis==1?i:j,axis==1?j:i,&unused,NAMES)-lc-login[j];
  hi_=fmax(hi_,x);lo_=fmin(lo_,x);z[count++]=(float)(x+hint_i);}
 buf[0][t]=hi_;buf[1][t]=lo_;__syncthreads();
 for(int d=128;d;d/=2){if(t<d){buf[0][t]=fmax(buf[0][t],buf[0][t+d]);buf[1][t]=fmin(buf[1][t],buf[1][t+d]);}__syncthreads();}
 if(!t){double ratio=1/(cap*othersum),center=log(ratio)-log1p(-ratio);
  lo=center-buf[0][0];hi=center-buf[1][0];v=fmax(lo,fmin(hi,hint_i));done=0;}
 __syncthreads();
 for(int it=0;it<120;it++){
  float d=(float)(v-hint_i);double S=0.,D=0.;int h=0;
  for(int j=t;j<nin;j+=256,h++){float p=1.f/(1.f+expf(-(z[h]+d)));double w=massin[j];S+=w*p;D+=w*(double)(p*(1.f-p));}
  __syncthreads();buf[0][t]=S;buf[1][t]=D;__syncthreads();
  for(int dd=128;dd;dd/=2){if(t<dd){buf[0][t]+=buf[0][t+dd];buf[1][t]+=buf[1][t+dd];}__syncthreads();}
  if(!t){double goal=1./cap,f=buf[0][0]-goal;
   if(fabs(f)<=tol*goal||hi-lo<=1.e-12*(1.+fabs(v)))done=1;
   else{if(f<0)lo=v;if(f>0)hi=v;double trial=v-f/fmax(buf[1][0],1.e-300);
    v=trial>lo&&trial<hi&&isfinite(trial)&&it%3!=2?trial:(lo+hi)*.5;}}
  __syncthreads();if(done)break;
 }
 if(!t){answer[i]=v;if(!done)atomicMax(failed,1);}
}
'''
_mixed = {}


def mixed_project(k, state, target, axis, initial, deadline, tol=1e-7):
    import cupy as cp
    from implicit import PARAMS, NAMES, DEVICE, arguments
    if time.monotonic() >= deadline:
        raise TimeoutError('Mixed projection deadline')
    size = k.m if axis == 1 else k.n; nin = k.n if axis == 1 else k.m; count = (nin + 255) // 256
    if count not in _mixed:
        src = DEVICE + MIXED.replace('PARAMS', PARAMS).replace('NAMES', NAMES).replace('MAXITEMS', str(count))
        _mixed[count] = cp.RawKernel(src, 'project', options=('--std=c++11',))
    if not hasattr(k, 'loga23'):
        k.loga23 = cp.log(k.a); k.logb23 = cp.log(k.b)
    inp = k.b if axis == 1 else k.a; lin = k.logb23 if axis == 1 else k.loga23
    out = k.a if axis == 1 else k.b; lout = k.loga23 if axis == 1 else k.logb23
    other = float(k.pb.b.sum() if axis == 1 else k.pb.a.sum()); answer = cp.empty(size)
    failed = cp.zeros(1, dtype=cp.int32)
    _mixed[count]((size,), (256,), arguments(k, state) + (np.int32(axis), out, inp, lout, lin,
        cp.ascontiguousarray(initial, dtype=cp.float64), np.float64(other), np.int32(nin), np.float64(tol), answer, failed))
    k.fp32_failed30 = failed if not hasattr(k, 'fp32_failed30') else cp.maximum(k.fp32_failed30, failed)
    return answer
