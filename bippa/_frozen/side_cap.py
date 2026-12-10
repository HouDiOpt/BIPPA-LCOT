"""Fused Phase I Y block for a bounded rowwise equality with zero right-hand side and X = 0.

The iteration is side_roots.side_solve (bracketed Newton per row, |f| <= 1e-11 a_i, at most 160 steps), with
f restricted to the columns where g != 0 (the other columns do not enter f or f'). One fused kernel per platform
(CUDA: one thread block per row; CPU: engine_cap_cpu.rwroot). primal_screen31 is computed from the final plan as before.
Installed by run_cap.py only; the frozen package files are not changed."""
import time, types
import numpy as np

ROOT_TOL = 1e-11
MAXIT = 160
KSRC = r'''
extern "C" __global__ void rwroot(int m,int n,int na,const int* cols,const double* la,const double* lb,const double* sw,
 const double* g,const double T,const double* C,const double kappa,const double* a,const double* b,double* x,const double tol,
 const int maxit,int* bad){
 int i=blockIdx.x;if(i>=m)return;int t=threadIdx.x;
 __shared__ double sf[256],sd[256];__shared__ double xs,lo,hi;__shared__ int stop;
 double lu=log(kappa*a[i]),li=la[i],si=sw[i],ti=tol*a[i];const double* c=C+(long long)i*n;
 if(t==0){xs=x[i];lo=-CUDART_INF;hi=CUDART_INF;stop=0;}
 __syncthreads();
 int it;
 for(it=0;it<maxit;it++){
  double xv=xs,f=0.,d=0.;
  for(int k=t;k<na;k+=blockDim.x){int j=cols[k];double gj=g[j];double z=li+lb[j]+(si-xv)*gj-T*c[j]-lu-log(b[j]);
   double p=1./(1.+exp(-z)),P=kappa*a[i]*b[j]*p;f+=P*gj;d-=P*(1.-p)*gj*gj;}
  sf[t]=f;sd[t]=d;__syncthreads();
  for(int s=blockDim.x/2;s;s>>=1){if(t<s){sf[t]+=sf[t+s];sd[t]+=sd[t+s];}__syncthreads();}
  if(t==0){f=sf[0];d=sd[0];
   if(fabs(f)<=ti)stop=1;
   else{if(f>0)lo=xv;if(f<0)hi=xv;double dd=d<-1e-300?d:-1e-300,tr=xv-f/dd;
    bool ok=isfinite(tr)&&tr>lo&&tr<hi;
    double fb=(isfinite(lo)&&isfinite(hi))?(lo+hi)/2:xv+(f>0?1.:-1.)*fmax(1.,fabs(xv));xs=ok?tr:fb;}}
  __syncthreads();if(stop)break;__syncthreads();
 }
 if(t==0){x[i]=xs;if(!stop)atomicAdd(bad,1);}
}
'''
_K = None


def applies(en):
    k = en.k; side = getattr(en, 'side', None)
    if side is None or not k.finite or len(side.rows) != 1 or getattr(k, 'generic_side34', False): return False
    r = side.rows[0]
    return r.kind == 'rowwise' and r.sense == 'eq' and bool(k.xp.all(r.rhs == 0)) and bool(k.xp.all(r.data['X'] == 0))


def install(en):
    """Replace en.side.solve by the fused root when the problem matches; returns True when installed."""
    if not applies(en): return False
    k = en.k; xp = k.xp; g = xp.ascontiguousarray(en.side.rows[0].data['V'][:, 0]); cols = xp.nonzero(g)[0].astype(xp.int32)
    T0 = dict(seconds=0., calls=0)
    def solve(side, base, w, deadline):
        global _K
        t_ = time.monotonic()
        if base.anchor is not None or len(base.sw) != 1: return side._fused_original(base, w, deadline)
        m, n = k.m, k.n; x = xp.ascontiguousarray(w[0].copy()); la = xp.ascontiguousarray(base.la); lb = xp.ascontiguousarray(base.lb)
        sw = xp.ascontiguousarray(base.sw[0]); T = float(base.T)
        if k.gpu:
            if _K is None: _K = xp.RawModule(code='#include <math_constants.h>\n' + KSRC, options=('--std=c++11',)).get_function('rwroot')
            bad = xp.zeros(1, dtype=xp.int32)
            _K((m,), (256,), (np.int32(m), np.int32(n), np.int32(cols.size), cols, la, lb, sw, g, np.float64(T), k.C, np.float64(k.capacity),
                              k.a, k.b, x, np.float64(ROOT_TOL), np.int32(MAXIT), bad))
            if int(bad[0]): raise RuntimeError('Bounded rowwise side did not converge')
            st = base.shifted(w=[-x]); rr = xp.empty(m); cc = xp.zeros(n); sv = xp.empty(m)
            for s in range(0, m, k.block):
                e = min(s + k.block, m); rs = slice(s, e); P = k.recover(k.qblock(st, rs, slice(None)), rs, slice(None))
                rr[rs] = P.sum(1); cc += P.sum(0); sv[rs] = P @ g
        else:
            import ctypes
            from engine_cap import _cpu_lib
            L = _cpu_lib(); vp = lambda a_: ctypes.c_void_p(a_.ctypes.data)
            rr = np.empty(m); cc = np.zeros(n); sv = np.empty(m); its = np.empty(m, np.int32)
            assert k.C.flags.c_contiguous
            bad = L.rwroot(ctypes.c_int(m), ctypes.c_int(n), ctypes.c_int(int(cols.size)), vp(cols), vp(la), vp(lb), vp(sw), vp(g), ctypes.c_double(T),
                           vp(k.C), ctypes.c_double(k.capacity), vp(k.a), vp(k.b), vp(x), ctypes.c_double(ROOT_TOL), ctypes.c_int(MAXIT),
                           vp(rr), vp(cc), vp(sv), vp(its))
            if bad: raise RuntimeError('Bounded rowwise side did not converge')
        k.primal_screen31 = max(float(xp.linalg.norm(xp.concatenate((rr - k.a, cc - k.b))) / (1 + xp.linalg.norm(xp.concatenate((k.a, k.b))))),
                                float(xp.linalg.norm(sv) / (1 + xp.linalg.norm(side.rows[0].rhs))))
        side.last_root_stats = [dict(fused=True)]; T0['seconds'] += time.monotonic() - t_; T0['calls'] += 1
        return [x]
    en.side._fused_original = en.side.solve; en.side.solve = types.MethodType(solve, en.side); en.side.fused_times = T0
    return True
