"""Fused kernels for the frozen M4 vector route on unbounded problems with one rowwise side row.

Scope: k.finite False, one rowwise row V = g: kind 'pm' (equality, zero rhs, g in {0,+c,-c};
closed-form root) or 'rowwise' (general g, eq/le, any rhs; safeguarded Newton per row). The step is the frozen phase1.M4.step written with fused passes:
  X block: row projection (one pass over C), column projection on C^T fused with the row sums
           of the projected plan (one pass), residual = ||rr - a|| / (1 + ||(a, b)||);
  Y block: closed-form +-c root over the nonzero columns of g only;
  statistics: one fused pass for the charged balance statistics (cheap.observe + negative
           reduced cost of balance_stats), same formulas and the same returned dict.
The iterates equal the frozen ones up to rounding (column sums after the column projection are
taken as b exactly). CPU: C++ (ctypes, one thread). GPU: cupy raw kernels.

install(en) swaps en.step and returns stats(en) for the solver loop.
"""
import ctypes, os, time, types
from pathlib import Path
import numpy as np


def _slack_p1():
    """Slack kernel in Phase I (always on in this package; see slack_rule.SLACK_P1)."""
    import slack_rule
    return slack_rule.enabled()

_SLACK_P1 = False
if _slack_p1():
    import slack_rule
    _SLACK_P1 = slack_rule.enabled()

_LIB = None


def _slack_gamma(cost, row_norm):
    # max-entry norms of the stored C in -T*C and the row data in -x*A.
    # Neither norm includes objective_scale, T, or rho.
    cost_norm = max(abs(float(cost.min())), abs(float(cost.max())))
    if not np.isfinite(cost_norm) or cost_norm <= 0 or np.any(~np.isfinite(row_norm)) or np.any(row_norm <= 0):
        raise ValueError('slack Phase I: the gamma rule requires finite positive cost and row norms')
    return cost_norm / row_norm


def _lib():
    global _LIB
    if _LIB is None:
        src = Path(__file__).with_name('side_fast.cpp')
        fast = False
        from native_library import load_native

        flags = ['-ffast-math', '-fno-finite-math-only'] if fast else [
            '-fopenmp-simd', '-fno-math-errno', '-fno-trapping-math', '-mprefer-vector-width=512'
        ]
        L = load_native(
            src, 'lcot-side-m4', 'side_fast', ['-march=native', *flags, '-fPIC', '-shared'],
            key_extra=b'fm' if fast else b'',
        )
        d = ctypes.POINTER(ctypes.c_double); ip = ctypes.POINTER(ctypes.c_int)
        I, F = ctypes.c_int, ctypes.c_double
        L.rowlse.argtypes = [d, I, I, d, d, d, d, F, d]
        L.colproj.argtypes = [d, I, I, d, d, d, d, F, d, d, d]
        L.sidepm.argtypes = [d, I, I, d, d, d, d, F, ip, I, ip, I, F, d]
        L.kkt.argtypes = [d, I, I, d, d, d, d, F, d, d, d, F, d, d]
        L.siderow.argtypes = [d, I, I, d, d, d, d, F, d, I, d, d, F, d, d]
        L.siderow.restype = I
        L.form_base.argtypes = [d, d, I, I, I, F, d, d]
        L.transpose.argtypes = [d, I, I, d]
        L.ypass.argtypes = [d, d, I, I, I, d, d, d, d]
        L.kkt_scalar.argtypes = [d, F, d, d, I, I, I, d, d, d, d, d, F, d, d, d]
        _LIB = L
    return _LIB


GPU_SRC = r'''
__device__ __forceinline__ void lse_push(double x,double& mx,double& s){
 if(x>mx){s=s*exp(mx-x)+1.;mx=x;}else s+=exp(x-mx);
}
// out[r] = logsumexp_k (u[r] + v[k] + sw[r]*g[k] - T*M[r,k]) with row-major M (R x K);
// mode 0: g indexed by k (rows of C); mode 1: g indexed by r, sw by k (rows of C^T).
extern "C" __global__ void lse(const double* M,int R,int K,const double* u,const double* v,
 const double* sw,const double* g,double T,int mode,double* out){
 int r=blockIdx.x,t=threadIdx.x;const double* row=M+(long)r*K;
 double mx=-1e308,s=0.;const double ur=u[r];
 for(int k=t;k<K;k+=256){
  double side=mode==0?sw[r]*g[k]:sw[k]*g[r];
  lse_push(ur+v[k]+side-T*row[k],mx,s);
 }
 __shared__ double smx[256],ss[256];smx[t]=mx;ss[t]=s;__syncthreads();
 for(int d=128;d;d>>=1){if(t<d){double m1=smx[t],m2=smx[t+d],s1=ss[t],s2=ss[t+d];
  double m=fmax(m1,m2);ss[t]=(s1>0?s1*exp(m1-m):0.)+(s2>0?s2*exp(m2-m):0.);smx[t]=m;}__syncthreads();}
 if(!t)out[r]=smx[0]+log(ss[0]);
}
extern "C" __global__ void sidepm(const double* C,int n,const double* la,const double* lb,
 const double* sw,const double* g,double T,const int* pos,int np,const int* neg,int nn,double c,double* v){
 int i=blockIdx.x,t=threadIdx.x;const double* row=C+(long)i*n;const double a=la[i],s=sw[i];
 double m1=-1e308,s1=0.,m2=-1e308,s2=0.;
 for(int k=t;k<np;k+=256){int j=pos[k];lse_push(a+lb[j]+s*g[j]-T*row[j],m1,s1);}
 for(int k=t;k<nn;k+=256){int j=neg[k];lse_push(a+lb[j]+s*g[j]-T*row[j],m2,s2);}
 __shared__ double A[256],B[256],D[256],E[256];A[t]=m1;B[t]=s1;D[t]=m2;E[t]=s2;__syncthreads();
 for(int d=128;d;d>>=1){if(t<d){
  double x1=A[t],x2=A[t+d],y1=B[t],y2=B[t+d],m=fmax(x1,x2);B[t]=(y1>0?y1*exp(x1-m):0.)+(y2>0?y2*exp(x2-m):0.);A[t]=m;
  x1=D[t];x2=D[t+d];y1=E[t];y2=E[t+d];m=fmax(x1,x2);E[t]=(y1>0?y1*exp(x1-m):0.)+(y2>0?y2*exp(x2-m):0.);D[t]=m;}
  __syncthreads();}
 if(!t)v[i]=((A[0]+log(B[0]))-(D[0]+log(E[0])))/(2*c);
}
extern "C" __global__ void kkt(const double* C,int n,const double* la,const double* lb,
 const double* sw,const double* g,double T,const double* A,const double* B,const double* W,
 double scale,double* rs,double* col){
 int i=blockIdx.x,t=threadIdx.x;const double* c=C+(long)i*n;const double a=la[i],s=sw[i],Ai=A[i],Wi=W[i];
 double v[7]={0,0,0,0,0,0,0};
 for(int j=t;j<n;j+=256){
  double q=a+lb[j]+s*g[j]-T*c[j];double P=exp(fmin(q,700.));
  double raw=scale*(c[j]+Ai+B[j]+Wi*g[j]);double ps=P*raw;
  v[0]+=P;v[1]+=scale*P*c[j];v[2]+=ps*ps;v[3]+=P*P;v[4]+=P*g[j];v[5]=fmax(v[5],-raw);
  double ng=fmin(raw,0.);v[6]+=ng*ng;atomicAdd(col+j,P);
 }
 __shared__ double sh[7][256];for(int h=0;h<7;h++)sh[h][t]=v[h];__syncthreads();
 for(int d=128;d;d>>=1){if(t<d)for(int h=0;h<7;h++){if(h==5)sh[h][t]=fmax(sh[h][t],sh[h][t+d]);else sh[h][t]+=sh[h][t+d];}__syncthreads();}
 if(!t){for(int h=0;h<7;h++)rs[(long)i*7+h]=sh[h][0];rs[(long)i*7+5]=fmax(rs[(long)i*7+5],0.);}
}
// General rowwise side root, block per row (see side_fast.cpp siderow).
__device__ double blocksum(double v,double* sh){int t=threadIdx.x;sh[t]=v;__syncthreads();
 for(int d=128;d;d>>=1){if(t<d)sh[t]+=sh[t+d];__syncthreads();}double r=sh[0];__syncthreads();return r;}
extern "C" __global__ void siderow(const double* C,int n,const double* la,const double* lb,const double* sw,
 const double* g,double T,const double* rhs,int le,const double* x0,const double* amass,double tol,double* out,double* fval,int* fails){
 int i=blockIdx.x,t=threadIdx.x;const double* c=C+(long)i*n;const double a=la[i],s=sw[i];
 __shared__ double sh[256];
 double x,lo=-1e308,hi=1e308,f,d;
 #define FEVAL(X) {double f_=0.,d_=0.;for(int j=t;j<n;j+=256){double gj=g[j];double P=exp(fmin(a+lb[j]+s*gj-T*c[j]-(X)*gj,700.));f_+=P*gj;d_+=P*gj*gj;} f=blocksum(f_,sh)-rhs[i];d=-blocksum(d_,sh);}
 x=x0[i];
 if(le){FEVAL(0.);if(f<=0){if(!t){out[i]=0.;fval[i]=f;}return;}lo=0.;x=fmax(x,0.);}
 FEVAL(x);bool ok=false;
 for(int it=0;it<160;it++){
  if(fabs(f)<=tol*amass[i]){ok=true;break;}
  if(f>0)lo=x;else hi=x;
  double trial=x-f/fmin(d,-1e-300);bool safe=isfinite(trial)&&trial>lo&&trial<hi;
  bool br=lo>-1e308&&hi<1e308;double fb=br?.5*(lo+hi):x+(f>0?1.:-1.)*fmax(1.,fabs(x));
  if(le)fb=fmax(fb,0.);x=safe?trial:fb;FEVAL(x);
 }
 if(!t){out[i]=x;fval[i]=f;if(!ok&&fabs(f)>tol*amass[i])atomicAdd(fails,1);}
}
// Scalar rows: per-row partial sums. D: R contiguous m x n arrays (R <= 4).
extern "C" __global__ void ypass_g(const double* E,const double* D,int R,int m,int n,const double* la,const double* lb,
 const double* coef,double* out){
 int i=blockIdx.x,t=threadIdx.x;long N=(long)m*n,o=(long)i*n;const double a=la[i];
 double v[21];for(int h=0;h<21;h++)v[h]=0.;
 for(int j=t;j<n;j+=256){double d[4]={0,0,0,0};double z=a+lb[j]+E[o+j];
  for(int r=0;r<R;r++){d[r]=D[r*N+o+j];z+=coef[r]*d[r];}
  double Y=exp(fmin(z,700.));v[0]+=Y;
  for(int r=0;r<R;r++){v[1+r]+=Y*d[r];for(int s=0;s<R;s++)v[1+R+r*R+s]+=Y*d[r]*d[s];}}
 __shared__ double sh[256];int K=1+R+R*R;
 for(int h=0;h<K;h++){sh[t]=v[h];__syncthreads();for(int dd=128;dd;dd>>=1){if(t<dd)sh[t]+=sh[t+dd];__syncthreads();}
  if(!t)out[(long)i*K+h]=sh[0];__syncthreads();}
}
extern "C" __global__ void kkt_scalar_g(const double* C,double T,const double* sw,const double* D,int R,int m,int n,
 const double* la,const double* lb,const double* A,const double* B,const double* W,double scale,double* rs,double* col){
 int i=blockIdx.x,t=threadIdx.x;long N=(long)m*n,o=(long)i*n;const double a=la[i],Ai=A[i];
 double v[9]={0,0,0,0,0,0,0,0,0};
 for(int j=t;j<n;j+=256){double c=C[o+j],z=a+lb[j]-T*c,raw=c+Ai+B[j];double d[4]={0,0,0,0};
  for(int r=0;r<R;r++){d[r]=D[r*N+o+j];z+=sw[r]*d[r];raw+=W[r]*d[r];}
  raw*=scale;double P=exp(fmin(z,700.)),ps=P*raw,ng=fmin(raw,0.);
  v[0]+=P;v[1]+=scale*P*c;v[2]+=ps*ps;v[3]+=P*P;v[4]+=ng*ng;for(int r=0;r<R;r++)v[5+r]+=P*d[r];atomicAdd(col+j,P);}
 __shared__ double sh[256];
 for(int h=0;h<5+R;h++){sh[t]=v[h];__syncthreads();for(int dd=128;dd;dd>>=1){if(t<dd)sh[t]+=sh[t+dd];__syncthreads();}
  if(!t)rs[(long)i*9+h]=sh[0];__syncthreads();}
}
'''
_GPU = None


def _gpu():
    global _GPU
    if _GPU is None:
        import cupy as cp
        mod = cp.RawModule(code=GPU_SRC + _specialised(), options=('--std=c++11',))
        _GPU = {k: mod.get_function(k) for k in ('lse', 'sidepm', 'kkt', 'siderow', 'ypass_g', 'kkt_scalar_g')}
        for r in range(1, 5):
            for k in ('ypass_g', 'kkt_scalar_g'): _GPU['%s%d' % (k, r)] = mod.get_function('%s%d' % (k, r))
    return _GPU


def _specialised():
    """copies of ypass_g and kkt_scalar_g with the row count R a compile-time constant (R = 1..4), so that the
    per-thread sums are indexed statically and stay in registers (the generic kernels index them at run time, which
    places them in local memory). Same arithmetic in the same order."""
    out = []
    for name in ('ypass_g', 'kkt_scalar_g'):
        i = GPU_SRC.index('extern "C" __global__ void %s(' % name); j = GPU_SRC.index('\n}\n', i) + 3; body = GPU_SRC[i:j]
        for r in range(1, 5):
            b = body.replace('void %s(' % name, 'void %s%d(' % (name, r)).replace(',int R,', ',int R_unused,')
            b = b.replace('{\n int i=blockIdx.x', '{\n const int R=%d;int i=blockIdx.x' % r, 1)
            assert 'const int R=%d' % r in b
            out.append(b)
    return '\n' + '\n'.join(out)


_GPU_ROW_SLACK_SRC = r'''
#include <math_constants.h>

// As in siderow, a block evaluates a single transport row at a time.
template <bool curvature_needed>
__device__ __forceinline__ void row_moments(const double* cost, int n, double a,
 const double* lb, double w, const double* g, double T, double x, double (&sums)[2][256]) {
    const int t = threadIdx.x;
    double lhs = 0., curvature = 0.;
    for (int j = t; j < n; j += 256) {
        const double gj = g[j];
        const double z = a + lb[j] + w * gj - T * cost[j];
        const double P = exp(fmin(z - x * gj, 700.));
        lhs += P * gj;
        if (curvature_needed) curvature += P * gj * gj;
    }
    sums[0][t] = lhs;
    if (curvature_needed) sums[1][t] = curvature;
    __syncthreads();
    for (int d = 128; d; d >>= 1) {
        if (t < d) {
            sums[0][t] += sums[0][t + d];
            if (curvature_needed) sums[1][t] += sums[1][t + d];
        }
        __syncthreads();
    }
}

extern "C" __global__ void siderow_lhs0(const double* C, int n, const double* la, const double* lb,
 const double* sw, const double* g, double T, double* out) {
    const int i = blockIdx.x;
    __shared__ double sums[2][256];
    row_moments<false>(C + (long)i * n, n, la[i], lb, sw[i], g, T, 0., sums);
    if (!threadIdx.x) out[i] = sums[0][0];
}

extern "C" __global__ void siderow_slack(const double* C, int n, const double* la, const double* lb,
 const double* sw, const double* g, double T, const double* rhs, const double* log_centre,
 const double* gamma, double gmax, const double* x0, const double* amass, double tol,
 double* out, double* fval, int* stats) {
    const int i = blockIdx.x, t = threadIdx.x;
    const double* cost = C + (long)i * n;
    const double a = la[i], w = sw[i];
    __shared__ double sums[2][256];
    __shared__ double x;
    __shared__ bool done;
    const double target = rhs[i], log_s = log_centre[i], gam = gamma[i];
    const double atol = tol * fmin(amass[i], 1. + fabs(target));
    double lo = -CUDART_INF, hi = CUDART_INF, f = 0.;
    int iters = 1;

    row_moments<true>(cost, n, a, lb, w, g, T, 0., sums);
    if (!t) {
        const double lhs0 = sums[0][0], curv0 = sums[1][0];
        f = (lhs0 - target) + exp(log_s);
        x = 0.;
        done = fabs(f) <= atol || isnan(f);
        if (!done) {
            const bool positive = f > 0.;
            if (positive) lo = 0.;
            else hi = 0.;
            const double gap0 = target - lhs0;
            x = gap0 > 0. ? gam * (log_s - log(gap0))
                          : (positive ? fmax(x0[i], 0.) : fmin(x0[i], 0.));
            if (gap0 > 0. && x > lo && x < hi) {
                const double ax = fabs(x);
                const double bound = curv0 * ax * exp(ax * gmax);
                if (bound <= .1 * atol) {
                    f = -curv0 * x;
                    done = true;
                }
            }
            if (!(x > lo && x < hi)) x = positive ? 1. : -1.;
        }
    }
    __syncthreads();

    // The CPU's 160-trial cap and count exclude the initial zero probe.
    for (int it = 1; it <= 160 && !done; ++it) {
        row_moments<true>(cost, n, a, lb, w, g, T, x, sums);
        if (!t) {
            const double lhs = sums[0][0], curvature = sums[1][0];
            const double slack = exp(log_s - x / gam);
            f = (lhs - target) + slack;
            iters = it;
            done = fabs(f) <= atol || isnan(f) || it == 160;
            if (!done) {
                if (f > 0.) lo = x;
                else hi = x;
                const double gap = target - lhs;
                // The slack-only point is a trial; evaluate its sign before updating the bracket.
                const double xs = f > 0. && gap > 0. && isfinite(slack)
                    ? gam * (log_s - log(gap)) : x;
                if (xs > x && xs < hi) {
                    x = xs;
                } else {
                    const double radius = fmax(1., fabs(x));
                    const double derivative = -curvature - slack / gam;
                    const double trial = x - f / fmin(derivative, -1e-300);
                    if (isfinite(trial) && trial > lo && trial < hi && fabs(trial - x) <= radius) {
                        x = trial;
                    } else if (isfinite(lo) && isfinite(hi)) {
                        x = .5 * lo + .5 * hi;
                    } else {
                        x += f > 0. ? radius : -radius;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!t) {
        out[i] = x;
        fval[i] = f;
        if (!isfinite(f) || fabs(f) > atol) atomicAdd(stats, 1);
        atomicMax(stats + 1, iters);
    }
}
'''
_GPU_ROW_SLACK = None


def _gpu_row_slack(cp):
    global _GPU_ROW_SLACK
    if _GPU_ROW_SLACK is None:
        mod = cp.RawModule(code=_GPU_ROW_SLACK_SRC, options=('--std=c++11',))
        _GPU_ROW_SLACK = mod.get_function('siderow_lhs0'), mod.get_function('siderow_slack')
    return _GPU_ROW_SLACK


def kind(en):
    """'pm' (eq, rhs 0, g in {0,+c,-c}), 'rowwise' (general g, eq/le, any rhs) or None."""
    k = getattr(en, 'k', None)
    if k is None or k.finite or en.q.anchor is not None or not k.rows: return None
    if all(r.kind in ('cost', 'dense') and len(r.rhs) == 1 and r.sense in ('eq', 'le') for r in k.rows) \
            and getattr(en, 'route_hint', None) != 'separable':
        return 'scalar'
    if len(k.rows) != 1 or k.rows[0].kind != 'rowwise': return None
    row = k.rows[0]
    if row.sense not in ('eq', 'le'): return None
    g = k.host(row.data['V'][:, 0]); c = float(np.max(np.abs(g)))
    if not c > 0: return None
    if row.sense == 'eq' and bool(k.xp.all(row.rhs == 0)) and bool(np.all((g == 0) | (g == c) | (g == -c))): return 'pm'
    return 'rowwise'


def supported(en): return kind(en) is not None


class Fast:
    def __init__(self, en):
        k = en.k; xp = k.xp; self.en = en; self.k = k; self.gpu = k.gpu
        if _SLACK_P1 and self.gpu and k.rows[0].sense == 'le' and k.rows[0].kind != 'rowwise':
            raise NotImplementedError('slack Phase I: CPU only')
        g = k.rows[0].data['V'][:, 0]; gh = k.host(g); self.c = float(np.max(np.abs(gh)))
        self.m, self.n = k.m, k.n; self.kind = kind(en); row = k.rows[0]
        self.le = row.sense == 'le'; self.rhs = xp.ascontiguousarray(row.rhs, dtype=xp.float64)
        self.side_fails = 0
        if self.gpu:
            import cupy as cp
            self.cp = cp; self.K = _gpu()
            self.C = cp.ascontiguousarray(k.C); self.CT = cp.ascontiguousarray(k.C.T)
            self.g = cp.ascontiguousarray(g, dtype=cp.float64)
            self.pos = cp.asarray(np.flatnonzero(gh == self.c).astype(np.int32))
            self.neg = cp.asarray(np.flatnonzero(gh == -self.c).astype(np.int32))
            self.rs = cp.empty((self.m, 7)); self.col = cp.zeros(self.n)
        else:
            self.L = _lib(); self.C = np.ascontiguousarray(k.C); self.CT = np.ascontiguousarray(k.C.T)
            self.g = np.ascontiguousarray(gh, dtype=float)
            self.pos = np.ascontiguousarray(np.flatnonzero(gh == self.c), dtype=np.int32)
            self.neg = np.ascontiguousarray(np.flatnonzero(gh == -self.c), dtype=np.int32)
            self.rs = np.empty((self.m, 7)); self.col = np.zeros(self.n)
        self.loga = xp.log(k.a); self.logb = xp.log(k.b)
        self.abnorm = 1 + float(xp.linalg.norm(xp.concatenate((k.a, k.b))))
        self.cost_norm = float(xp.linalg.norm(k.C)) * en.objective_scale

        if _SLACK_P1 and self.kind == 'rowwise' and self.le:
            if self.gpu:
                self._row_slack = None
                self.side_rowwise = self._side_rowwise_slack_gpu
            else:
                d = ctypes.POINTER(ctypes.c_double)
                I, F = ctypes.c_int, ctypes.c_double
                self._siderow_slack = self.L.siderow_slack
                self._siderow_slack.argtypes = [d, I, I, d, d, d, d, F, d, d, d, F, d, d, F,
                                                d, d, ctypes.POINTER(I)]
                self._siderow_slack.restype = I
                self._row_slack = None
                self.side_rowwise = self._side_rowwise_slack

    # --- primitives --------------------------------------------------------------------
    def _p(self, x): return x.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    def _c(self, x): return np.ascontiguousarray(x, dtype=float)

    def rowlse(self, la, lb, sw, T):
        if self.gpu:
            cp = self.cp; out = cp.empty(self.m)
            self.K['lse']((self.m,), (256,), (self.C, np.int32(self.m), np.int32(self.n), cp.ascontiguousarray(la),
                          cp.ascontiguousarray(lb), cp.ascontiguousarray(sw), self.g, np.float64(T), np.int32(0), out))
            return out
        la, lb, sw = self._c(la), self._c(lb), self._c(sw); out = np.empty(self.m)
        self.L.rowlse(self._p(self.C), self.m, self.n, self._p(la), self._p(lb), self._p(sw), self._p(self.g), T, self._p(out))
        return out

    def colproj(self, la, lb, sw, T):
        """shift_j = log b_j - lse_i q_ij and rr_i = row sums of the column-projected plan."""
        k = self.k
        if self.gpu:
            cp = self.cp; out = cp.empty(self.n)
            # rows of C^T: u = lb (index j), v = la (index i), side = sw_i * g_j -> mode 1
            self.K['lse']((self.n,), (256,), (self.CT, np.int32(self.n), np.int32(self.m), cp.ascontiguousarray(lb),
                          cp.ascontiguousarray(la), cp.ascontiguousarray(sw), self.g, np.float64(T), np.int32(1), out))
            shift = self.logb - out
            rr = cp.exp(self.rowlse(la, lb + shift, sw, T))
            return shift, rr
        la, lb, sw = self._c(la), self._c(lb), self._c(sw)
        shift = np.empty(self.n); rr = np.empty(self.m); bm = self._c(k.b)
        self.L.colproj(self._p(self.CT), self.m, self.n, self._p(la), self._p(lb), self._p(sw), self._p(self.g), T,
                       self._p(bm), self._p(shift), self._p(rr))
        return shift, rr

    def side(self, la, lb, sw, T, x0=None):
        if self.kind == 'rowwise': return self.side_rowwise(la, lb, sw, T, x0)
        if self.gpu:
            cp = self.cp; v = cp.empty(self.m)
            self.K['sidepm']((self.m,), (256,), (self.C, np.int32(self.n), cp.ascontiguousarray(la), cp.ascontiguousarray(lb),
                             cp.ascontiguousarray(sw), self.g, np.float64(T), self.pos, np.int32(len(self.pos)),
                             self.neg, np.int32(len(self.neg)), np.float64(self.c), v))
            return v
        la, lb, sw = self._c(la), self._c(lb), self._c(sw); v = np.empty(self.m)
        ip = ctypes.POINTER(ctypes.c_int)
        self.L.sidepm(self._p(self.C), self.m, self.n, self._p(la), self._p(lb), self._p(sw), self._p(self.g), T,
                      self.pos.ctypes.data_as(ip), len(self.pos), self.neg.ctypes.data_as(ip), len(self.neg), self.c, self._p(v))
        return v

    def side_rowwise(self, la, lb, sw, T, x0):
        k = self.k; out = k.xp.empty(self.m); fval = k.xp.empty(self.m)
        if self.gpu:
            cp = self.cp; fails = cp.zeros(1, dtype=cp.int32)
            self.K['siderow']((self.m,), (256,), (self.C, np.int32(self.n), cp.ascontiguousarray(la), cp.ascontiguousarray(lb),
                              cp.ascontiguousarray(sw), self.g, np.float64(T), self.rhs, np.int32(self.le),
                              cp.ascontiguousarray(x0), k.a, np.float64(1e-11), out, fval, fails))
            nf = int(fails[0])
        else:
            la, lb, sw, x0 = self._c(la), self._c(lb), self._c(sw), self._c(x0); am = self._c(k.a)
            nf = self.L.siderow(self._p(self.C), self.m, self.n, self._p(la), self._p(lb), self._p(sw), self._p(self.g), T,
                                self._p(self.rhs), int(self.le), self._p(x0), self._p(am), 1e-11, self._p(out), self._p(fval))
        if nf: raise RuntimeError(f'Fused rowwise side root failed on {nf} rows')
        return out

    def _side_rowwise_slack(self, la, lb, sw, T, x0):
        la, lb, sw, x0 = (self._c(x) for x in (la, lb, sw, x0))
        am = self._c(self.k.a)
        state = self._row_slack
        if state is None:
            gamma = _slack_gamma(self.C, self.c)
            V = slack_rule.scale_v(np, self.rhs, am * self.g.min())
            lhs0 = np.empty(self.m)
            for start in range(0, self.m, 512):
                rows = slice(start, start + 512)
                plan = la[rows, None] + lb + sw[rows, None] * self.g - T * self.C[rows]
                np.minimum(plan, 700., out=plan)
                np.exp(plan, out=plan)
                lhs0[rows] = np.einsum('ij,j->i', plan, self.g)
            state = slack_rule.RowSlack(np, self.rhs, lhs0, V, gamma)

        log_centre = self._c(state.log_s)
        with np.errstate(under='ignore'):
            centre = self._c(state.value(0.))
        out = np.empty(self.m)
        fval = np.empty_like(out)
        max_iters = ctypes.c_int()
        nf = self._siderow_slack(
            self._p(self.C), self.m, self.n, self._p(la), self._p(lb), self._p(sw), self._p(self.g), T,
            self._p(self.rhs), self._p(centre), self._p(log_centre), float(state.gamma[0]),
            self._p(x0), self._p(am), 1e-11, self._p(out), self._p(fval), ctypes.byref(max_iters))
        if nf:
            raise RuntimeError(f'Fused slack rowwise side root failed on {nf} rows')
        if self._row_slack is None:
            self._row_slack = state
            slack_rule.register('side_fast.rowwise', state)
        state.commit(out, np.abs(fval) / (1 + np.abs(self.rhs)), max_iters.value)
        return out

    def _side_rowwise_slack_gpu(self, la, lb, sw, T, x0):
        cp = self.cp
        lhs0_kernel, root_kernel = _gpu_row_slack(cp)
        grid, block = (self.m,), (256,)
        args = (self.C, np.int32(self.n), cp.ascontiguousarray(la), cp.ascontiguousarray(lb),
                cp.ascontiguousarray(sw), self.g, np.float64(T))
        am = cp.ascontiguousarray(self.k.a)
        state = self._row_slack
        if state is None:
            # C in -T*C and g in -x*g give the max-entry norms; V uses the mass a_i
            # and the minimum g_j in the same row units as rhs_i.
            gamma = _slack_gamma(self.C, self.c)
            V = slack_rule.scale_v(cp, self.rhs, am * self.g.min())
            lhs0 = cp.empty(self.m)
            lhs0_kernel(grid, block, (*args, lhs0))
            state = slack_rule.RowSlack(cp, self.rhs, lhs0, V, gamma)

        out = cp.empty(self.m)
        fval = cp.empty_like(out)
        stats = cp.zeros(2, dtype=cp.int32)
        root_kernel(grid, block, (*args, self.rhs, state.log_s, state.gamma, np.float64(self.c),
                                 cp.ascontiguousarray(x0), am, np.float64(1e-11), out, fval, stats))
        nf, max_iters = cp.asnumpy(stats)
        if nf:
            raise RuntimeError(f'Fused slack rowwise side root failed on {nf} rows')
        if self._row_slack is None:
            self._row_slack = state
            slack_rule.register('side_fast.rowwise', state)
        state.commit(out, cp.abs(fval) / (1 + cp.abs(self.rhs)), max_iters)
        return out

    # --- fused Phase I step -----------------------------------------------------------
    def step(self, deadline):
        en = self.en; k = self.k; xp = k.xp; rho = en.rho; q = en.q
        target = en.cfg['theta'] * max(en.last_pair); T1 = q.T + 1 / rho
        la0 = q.la; lb0 = q.lb - en.zb / rho; sw0 = q.sw[0] - en.zw[0] / rho
        a = en.a / rho; b = en.b / rho
        for it in range(10):
            if time.monotonic() >= deadline: raise TimeoutError('Fused Phase I marginal update reached its deadline')
            a = self.rowlse(la0, lb0 - b, sw0, T1) - self.loga
            shift, rr = self.colproj(la0 - a, lb0, sw0, T1); b = -shift
            residual = float(xp.linalg.norm(rr - k.a)) / self.abnorm
            if residual <= target: break
        from vector import State
        la1 = q.la - a; lb1 = q.lb - b; sw1 = q.sw[0]
        v = self.side(la1, lb1, sw1, T1, en.w[0] / rho)
        en.q = State(la1, lb1, [sw1 - v], T1, q.anchor)
        en.zb = (1 - en.s) * en.zb; en.zw = [(1 - en.s) * en.zw[0] + en.s * rho * v]
        en.a, en.b, en.w = rho * a, rho * b, [rho * v]; en.it += 1
        en.meta = dict(sweeps=it + 1, r_inner=residual, inner_target=target, K_max=10,
                       inner_converged=residual <= target, precision='FP64 fused', next_inner_cap=10)
        k.sync(); en.screen = 0.

    # --- charged balance statistics (balance_stats.balance for this route) -------------
    def stats(self, en=None, route=None, reference=None):
        en = self.en; k = self.k; xp = k.xp; q = en.q; scale = en.objective_scale
        if self.gpu:
            cp = self.cp; self.col.fill(0)
            self.K['kkt']((self.m,), (256,), (self.C, np.int32(self.n), cp.ascontiguousarray(q.la), cp.ascontiguousarray(q.lb),
                          cp.ascontiguousarray(q.sw[0]), self.g, np.float64(q.T), cp.ascontiguousarray(en.a),
                          cp.ascontiguousarray(en.b), cp.ascontiguousarray(en.w[0]), np.float64(scale), self.rs, self.col))
        else:
            la, lb, sw, A, B, W = (self._c(x) for x in (q.la, q.lb, q.sw[0], en.a, en.b, en.w[0]))
            self.L.kkt(self._p(self.C), self.m, self.n, self._p(la), self._p(lb), self._p(sw), self._p(self.g), q.T,
                       self._p(A), self._p(B), self._p(W), scale, self._p(self.rs), self._p(self.col))
        rs = self.rs; row = k.rows[0]
        rm = xp.concatenate((rs[:, 0] - k.a, self.col - k.b))
        em = xp.linalg.norm(rm) / self.abnorm
        sums = rs.sum(0)
        ww = scale * en.w[0]
        dobj = -scale * (k.a @ en.a + k.b @ en.b) - row.rhs @ ww
        res = rs[:, 4] - row.rhs
        viol = xp.maximum(res, 0) if self.le else res
        sign2 = xp.sum(xp.minimum(ww, 0) ** 2) if self.le else xp.asarray(0.)
        comp2 = xp.sum((ww * res) ** 2) if self.le else xp.asarray(0.)
        es = xp.sqrt(xp.sum(viol ** 2)) / (1 + xp.sqrt(xp.sum(row.rhs ** 2)))
        ep = xp.maximum(em, es)
        ed = xp.maximum(xp.sqrt(sums[6]), xp.sqrt(sign2)) / (1 + self.cost_norm)
        po = sums[1]; eg = xp.abs(po - dobj) / (1 + xp.abs(po) + xp.abs(dobj))
        vals = xp.stack([xp.asarray(x) for x in (po, dobj, ep, ed, eg, xp.sqrt(sums[2] + comp2))])
        po, dobj, ep, ed, eg, comp = (float(x) for x in k.host(vals))
        return dict(pobj=po, dobj=dobj, eta_p=ep, eta_d=ed, eta_g=eg, eta_max=max(ep, ed, eg), complementarity_l2=comp)


class FastScalar(Fast):
    """Scalar side rows (R <= 4 rows, eq/le; R > 4: FastScalarN): D_r stored dense. X block on the base
    E = -T C + sum_r c_r D_r (formed once per step), Y block = projected Newton on the R multipliers."""
    def __init__(self, en):
        k = en.k; xp = k.xp; self.en = en; self.k = k; self.gpu = k.gpu; self.kind = 'scalar'
        if _SLACK_P1 and self.gpu and len(k.rows) > SCALAR_UNROLLED and any(r.sense == 'le' for r in k.rows):
            raise NotImplementedError('slack Phase I: CPU only')
        self.m, self.n = k.m, k.n; self.R = len(k.rows)
        D = xp.empty((self.R, self.m, self.n))
        for r in range(self.R):
            for s in range(0, self.m, 512): D[r, s:s + 512] = k.side_block(r, slice(s, min(self.m, s + 512)), slice(None))
        self.D = D; self.le = np.array([r.sense == 'le' for r in k.rows]); self.rhs = np.array([float(k.host(r.rhs)[0]) for r in k.rows])
        if hasattr(k, 'operator_cache34'): k.operator_cache34 = [D[r] for r in range(self.R)]   # views of D, no copy
        self.zero_m = xp.zeros(self.m); self.zero_n = xp.zeros(self.n)
        if self.gpu:
            import cupy as cp
            self.cp = cp; self.K = _gpu(); self.C = cp.ascontiguousarray(k.C); self.E = cp.empty_like(self.C)
        else:
            self.L = _lib(); self.C = np.ascontiguousarray(k.C); self.E = np.empty_like(self.C); self.ET = np.empty_like(self.C)
        self.g = self.zero_n
        self.loga = xp.log(k.a); self.logb = xp.log(k.b)
        self.abnorm = 1 + float(xp.linalg.norm(xp.concatenate((k.a, k.b))))
        self.cost_norm = float(xp.linalg.norm(k.C)) * en.objective_scale
        self.side_fails = 0; self.newton_its = []
        if _SLACK_P1 and self.le.any():
            self._slack_rows = np.flatnonzero(self.le)
            self._row_slack = None
            self.side_scalar = self._side_scalar_slack

    def base(self, T, coef):
        if self.gpu:
            E = -T * self.C
            for r in range(self.R): E += float(coef[r]) * self.D[r]
            self.E = E; self.ET = None
        else:
            cf = self._c(np.asarray(coef, float))
            self.L.form_base(self._p(self.C), self._p(self.D), self.R, self.m, self.n, T, self._p(cf), self._p(self.E))
            self.L.transpose(self._p(self.E), self.m, self.n, self._p(self.ET))

    def rowlse(self, la, lb, sw, T):
        if self.gpu:
            cp = self.cp; out = cp.empty(self.m)
            self.K['lse']((self.m,), (256,), (self.E, np.int32(self.m), np.int32(self.n), cp.ascontiguousarray(la), cp.ascontiguousarray(lb),
                          self.zero_m, self.zero_n, np.float64(-1.), np.int32(0), out))
            return out
        la, lb = self._c(la), self._c(lb); out = np.empty(self.m)
        self.L.rowlse(self._p(self.E), self.m, self.n, self._p(la), self._p(lb), self._p(self.zero_m), self._p(self.zero_n), -1., self._p(out))
        return out

    def colproj(self, la, lb, sw, T):
        k = self.k
        if self.gpu:
            cp = self.cp; out = cp.empty(self.n); ET = cp.ascontiguousarray(self.E.T) if self.ET is None else self.ET; self.ET = ET
            self.K['lse']((self.n,), (256,), (ET, np.int32(self.n), np.int32(self.m), cp.ascontiguousarray(lb), cp.ascontiguousarray(la),
                          self.zero_m, self.zero_n, np.float64(-1.), np.int32(1), out))
            shift = self.logb - out; rr = cp.exp(self.rowlse(la, lb + shift, None, None)); return shift, rr
        la, lb = self._c(la), self._c(lb); shift = np.empty(self.n); rr = np.empty(self.m); bm = self._c(k.b)
        self.L.colproj(self._p(self.ET), self.m, self.n, self._p(la), self._p(lb), self._p(self.zero_m), self._p(self.zero_n), -1.,
                       self._p(bm), self._p(shift), self._p(rr))
        return shift, rr

    def ypass(self, la, lb, coef):
        R = self.R; K = 1 + R + R * R
        if self.gpu:
            cp = self.cp; out = cp.empty((self.m, K))
            self.K['ypass_g%d' % R if 1 <= R <= 4 else 'ypass_g']((self.m,), (256,), (self.E, self.D, np.int32(R), np.int32(self.m), np.int32(self.n), cp.ascontiguousarray(la),
                              cp.ascontiguousarray(lb), cp.asarray(np.asarray(coef, float)), out))
            o = cp.asnumpy(out.sum(0))
        else:
            la, lb = self._c(la), self._c(lb); cf = self._c(np.asarray(coef, float)); o = np.empty(K)
            self.L.ypass(self._p(self.E), self._p(self.D), R, self.m, self.n, self._p(la), self._p(lb), self._p(cf), self._p(o))
        return o[0], o[1:1 + R], o[1 + R:].reshape(R, R)

    def side_scalar(self, la, lb, zc, v0):
        """Projected damped Newton on phi(v) = sum Y(v) + rhs.v, Y(v) = exp(la+lb+E + sum (zc_r - v_r) D_r),
        v_le >= 0; the steps, tolerance (1e-11) and globalization of the frozen generic_side.solve."""
        R = self.R; rhs = self.rhs; le = self.le; v = np.where(le, np.maximum(v0, 0), v0).astype(float)
        def at(v):
            s0, side, H = self.ypass(la, lb, zc - v); return side - rhs, H, s0 + rhs @ v
        f, H, value = at(v)
        for it in range(160):
            projected = np.where(le, v - np.maximum(v + f, 0), -f)
            if float(np.max(np.abs(projected))) <= 1e-11: break
            active = (~le) | (v > 0) | (f > 0)
            direction = np.zeros(R); block = H[np.ix_(active, active)]
            reg = 1e-14 * max(float(np.max(np.abs(np.diag(block)), initial=0)), 1e-300)
            try: direction[active] = np.linalg.solve(block + np.eye(len(block)) * reg, f[active])
            except np.linalg.LinAlgError: direction[active] = np.linalg.lstsq(block, f[active], rcond=1e-14)[0]
            radius = 1. + float(np.max(np.abs(v), initial=0.))
            if not np.isfinite(direction).all() or float(f @ direction) <= 0:
                direction = np.where(active, f, 0.); mag = float(np.max(np.abs(direction), initial=0.))
                if mag > 0: direction *= radius / mag
            mag = float(np.max(np.abs(direction), initial=0.))
            if mag > radius: direction *= radius / mag
            step = 1.
            for line in range(40):
                trial = v + step * direction; trial = np.where(le, np.maximum(trial, 0), trial)
                nf, nH, nval = at(trial); slope = float((-f) @ (trial - v))
                nproj = np.where(le, trial - np.maximum(trial + nf, 0), -nf)
                # Also accept a halved projected residual: the sum phi carries rounding of order
                # 1e-14 relative (m*n terms), larger than the last Newton decreases.
                if (slope <= 0 and nval <= value + 1e-4 * slope + 2e-15 * max(1., abs(value))) or \
                        float(np.max(np.abs(nproj))) <= .5 * float(np.max(np.abs(projected))):
                    v, f, H, value = trial, nf, nH, nval; break
                step *= .5
            else: raise RuntimeError('Fused scalar side Newton line search failed')
        else: raise RuntimeError('Fused scalar side Newton did not converge')
        self.newton_its.append(it + 1)
        return v

    def _side_scalar_slack(self, la, lb, zc, v0):
        rhs = self.rhs
        rows = self._slack_rows
        state = self._row_slack
        if state is None:
            if self.gpu:
                cp = self.cp
                # D is the coefficient in -x*D and C in -T*C. V subtracts the
                # a-weighted column minima of D from rhs, all in the stored row units.
                row_mins = self.D.min(axis=2)
                norms = cp.maximum(cp.abs(row_mins.min(axis=1)), cp.abs(self.D.max(axis=(1, 2))))
                row_stats = cp.asnumpy(cp.stack((norms, row_mins @ self.k.a)))
                row_norm, rowmin_sum = row_stats[:, rows]
            else:
                row_norm = np.array([max(abs(self.D[r].min()), abs(self.D[r].max())) for r in rows])
            gamma = _slack_gamma(self.C, row_norm)
            if not self.gpu:
                rowmin_sum = np.array([self.k.a @ self.D[r].min(axis=1) for r in rows])
            V = slack_rule.scale_v(np, rhs[rows], rowmin_sum)
            _, lhs0, _ = self.ypass(la, lb, zc)
            state = slack_rule.RowSlack(np, rhs[rows], lhs0[rows], V, gamma)

        def at(v):
            with np.errstate(over='ignore', under='ignore'):
                slack = state.value(v[rows])
            mass, side, H = self.ypass(la, lb, zc - v)
            f = side - rhs
            f[rows] += slack
            H[rows, rows] += slack / state.gamma
            return f, H, mass + rhs @ v + float(state.gamma @ slack)   # dual term gamma*s: d/dv = -s

        v = np.array(v0, dtype=float, copy=True)
        f, H, value = at(v)
        for it in range(160):
            residual = float(np.max(np.abs(f)))
            if residual <= 1e-11:
                break
            reg = 1e-14 * max(float(np.max(np.abs(np.diag(H)))), 1e-300)
            try:
                direction = np.linalg.solve(H + np.eye(self.R) * reg, f)
            except np.linalg.LinAlgError:
                direction = np.linalg.lstsq(H, f, rcond=1e-14)[0]
            if not np.isfinite(direction).all() or float(f @ direction) <= 0:
                direction = f.copy()
            radius = 1. + float(np.max(np.abs(v)))
            magnitude = float(np.max(np.abs(direction)))
            if magnitude > radius:
                direction *= radius / magnitude
            step = 1.
            for line in range(40):
                trial = v + step * direction
                nf, nH, nval = at(trial)
                slope = float(-f @ (trial - v))
                if np.isfinite(nval) and np.isfinite(nf).all() and (
                    (slope <= 0 and nval <= value + 1e-4 * slope + 2e-15 * max(1., abs(value)))
                    or float(np.max(np.abs(nf))) <= .5 * residual
                ):
                    v, f, H, value = trial, nf, nH, nval
                    break
                step *= .5
            else:
                raise RuntimeError('Fused slack scalar side Newton line search failed')
        else:
            raise RuntimeError('Fused slack scalar side Newton did not converge')

        if self._row_slack is None:
            self._row_slack = state
            slack_rule.register('side_fast.scalar', state)
        state.commit(v[rows], np.abs(f[rows]) / (1 + np.abs(rhs[rows])), it + 1)
        self.newton_its.append(it + 1)
        return v

    def step(self, deadline):
        en = self.en; k = self.k; xp = k.xp; rho = en.rho; q = en.q
        target = en.cfg['theta'] * max(en.last_pair); T1 = q.T + 1 / rho
        sw = np.array([float(k.host(x).ravel()[0]) for x in q.sw]); zw = np.array([float(k.host(x).ravel()[0]) for x in en.zw])
        la0 = q.la; lb0 = q.lb - en.zb / rho
        self.base(T1, sw - zw / rho)
        a = en.a / rho; b = en.b / rho
        for it in range(10):
            if time.monotonic() >= deadline: raise TimeoutError('Fused Phase I marginal update reached its deadline')
            a = self.rowlse(la0, lb0 - b, None, None) - self.loga
            shift, rr = self.colproj(la0 - a, lb0, None, None); b = -shift
            residual = float(xp.linalg.norm(rr - k.a)) / self.abnorm
            if residual <= target: break
        from vector import State
        la1 = q.la - a; lb1 = q.lb - b
        w0 = np.array([float(k.host(x).ravel()[0]) for x in en.w])
        v = self.side_scalar(la1, lb1, zw / rho, w0 / rho)
        en.q = State(la1, lb1, [xp.asarray([s - vv]) for s, vv in zip(sw, v)], T1, q.anchor)
        en.zb = (1 - en.s) * en.zb; en.zw = [xp.asarray([(1 - en.s) * z + en.s * rho * vv]) for z, vv in zip(zw, v)]
        en.a, en.b, en.w = rho * a, rho * b, [xp.asarray([rho * vv]) for vv in v]; en.it += 1
        en.meta = dict(sweeps=it + 1, r_inner=residual, inner_target=target, K_max=10, inner_converged=residual <= target,
                       precision='FP64 fused scalar', next_inner_cap=10, newton=self.newton_its[-1])
        k.sync(); en.screen = 0.

    def stats(self, en=None, route=None, reference=None):
        en = self.en; k = self.k; xp = k.xp; q = en.q; scale = en.objective_scale; R = self.R
        sw = np.array([float(k.host(x).ravel()[0]) for x in q.sw]); W = np.array([float(k.host(x).ravel()[0]) for x in en.w])
        if self.gpu:
            cp = self.cp; rs = cp.empty((self.m, 9)); col = cp.zeros(self.n)
            self.K['kkt_scalar_g%d' % R if 1 <= R <= 4 else 'kkt_scalar_g']((self.m,), (256,), (self.C, np.float64(q.T), cp.asarray(sw), self.D, np.int32(R), np.int32(self.m),
                                   np.int32(self.n), cp.ascontiguousarray(q.la), cp.ascontiguousarray(q.lb), cp.ascontiguousarray(en.a),
                                   cp.ascontiguousarray(en.b), cp.asarray(W), np.float64(scale), rs, col))
            side = cp.asnumpy(rs[:, 5:5 + R].sum(0)); rs = rs[:, :5]
        else:
            rs = np.empty((self.m, 5)); col = np.empty(self.n); side = np.empty(R)
            la, lb, A, B = (self._c(x) for x in (q.la, q.lb, en.a, en.b))
            self.L.kkt_scalar(self._p(self.C), q.T, self._p(self._c(sw)), self._p(self.D), R, self.m, self.n, self._p(la), self._p(lb),
                              self._p(A), self._p(B), self._p(self._c(W)), scale, self._p(rs), self._p(col), self._p(side))
        rm = xp.concatenate((rs[:, 0] - k.a, col - k.b)); em = float(xp.linalg.norm(rm)) / self.abnorm
        sums = [float(x) for x in k.host(rs.sum(0))]
        ww = scale * W; res = side - self.rhs
        viol = np.where(self.le, np.maximum(res, 0), res)
        sign2 = float(np.sum(np.where(self.le, np.minimum(ww, 0), 0) ** 2)); comp2 = float(np.sum(np.where(self.le, ww * res, 0) ** 2))
        dobj = -scale * float(k.a @ en.a + k.b @ en.b) - float(self.rhs @ ww)
        es = float(np.linalg.norm(viol)) / (1 + float(np.linalg.norm(self.rhs)))
        ep = max(em, es); ed = max(np.sqrt(sums[4]), np.sqrt(sign2)) / (1 + self.cost_norm)
        po = sums[1]; eg = abs(po - dobj) / (1 + abs(po) + abs(dobj))
        return dict(pobj=po, dobj=dobj, eta_p=ep, eta_d=ed, eta_g=eg, eta_max=max(ep, ed, eg), complementarity_l2=np.sqrt(sums[2] + comp2))



SCALAR_UNROLLED = 4      # R <= 4: unrolled CPU/GPU kernels; R > 4: FastScalarN (same iteration, R-row sums by matrix products)


_LIBN = None


def _libn():
    """sidefn.cpp (R > 4 CPU kernels), compiled with the side_fast.cpp flags."""
    global _LIBN
    if _LIBN is None:
        from native_library import load_native

        src = Path(__file__).with_name('sidefn.cpp')
        L = load_native(
            src, 'lcot-side-m4', 'sidefn',
            ['-march=native', '-fopenmp-simd', '-fno-math-errno', '-fno-trapping-math',
             '-mprefer-vector-width=512', '-fPIC', '-shared'],
        )
        d = ctypes.POINTER(ctypes.c_double); I, F = ctypes.c_int, ctypes.c_double
        L.ypass_n.argtypes = [d, d, I, I, I, d, d, d, d]
        L.kkt_n.argtypes = [d, F, d, d, I, I, I, d, d, d, d, d, F, d, d, d]
        _LIBN = L
    return _LIBN


class FastScalarN(FastScalar):
    """Scalar side rows, R > 4 : the same X block, Y-block Newton and statistics as FastScalar.
    Only the R-row sums are formed differently: on row blocks B of D (R x |B| n), f = D_B Y, H = (D_B * Y) D_B^T and
    side = D_B P are matrix products (BLAS / cuBLAS), so the cost is O(R^2 m n) flops at matrix-product speed and the
    kernels need no fixed row bound."""
    BLOCK = 1 << 18      # entries per row block (|B| n)

    def _blocks(self):
        bs = max(1, self.BLOCK // self.n)
        for s in range(0, self.m, bs): yield s, min(self.m, s + bs)

    def ypass(self, la, lb, coef):
        if not self.gpu:
            R = self.R; o = np.empty(1 + R + R * R); la, lb = self._c(la), self._c(lb); cf = self._c(np.asarray(coef, float))
            _libn().ypass_n(self._p(self.E), self._p(self.D), R, self.m, self.n, self._p(la), self._p(lb), self._p(cf), self._p(o))
            return o[0], o[1:1 + R], o[1 + R:].reshape(R, R)
        xp = self.k.xp; R = self.R; la = xp.asarray(la); lb = xp.asarray(lb); c = xp.asarray(np.asarray(coef, float))
        s0 = 0.; f = xp.zeros(R); H = xp.zeros((R, R))
        for s, e in self._blocks():
            Db = self.D[:, s:e].reshape(R, -1)
            z = (la[s:e, None] + lb[None, :] + self.E[s:e]).ravel() + c @ Db
            Y = xp.exp(xp.minimum(z, 700.)); del z
            s0 += float(Y.sum()); f += Db @ Y; H += (Db * Y) @ Db.T
        return s0, self.k.host(f), self.k.host(H)

    def stats(self, en=None, route=None, reference=None):
        en = self.en; k = self.k; xp = k.xp; q = en.q; scale = en.objective_scale; R = self.R
        sw = np.array([float(k.host(x).ravel()[0]) for x in q.sw]); W = np.array([float(k.host(x).ravel()[0]) for x in en.w])
        swd, Wd = xp.asarray(sw), xp.asarray(W); la, lb, A, B = (xp.asarray(x) for x in (q.la, q.lb, en.a, en.b))
        rs = xp.empty((self.m, 5)); col = xp.zeros(self.n); side = xp.zeros(R)
        if not self.gpu:
            la, lb, A, B = (self._c(x) for x in (q.la, q.lb, en.a, en.b))
            _libn().kkt_n(self._p(self.C), q.T, self._p(self._c(sw)), self._p(self.D), R, self.m, self.n, self._p(la), self._p(lb),
                          self._p(A), self._p(B), self._p(self._c(W)), scale, self._p(rs), self._p(col), self._p(side))
        for s, e in (() if not self.gpu else self._blocks()):
            Db = self.D[:, s:e].reshape(R, -1); C = self.C[s:e]; h = e - s
            P = xp.exp(xp.minimum((la[s:e, None] + lb[None, :] - q.T * C).ravel() + swd @ Db, 700.))
            raw = scale * ((C + A[s:e, None] + B[None, :]).ravel() + Wd @ Db)
            side += Db @ P; P2 = P.reshape(h, self.n)
            rs[s:e, 0] = P2.sum(1); rs[s:e, 1] = scale * (P2 * C).sum(1)
            rs[s:e, 2] = ((P * raw) ** 2).reshape(h, self.n).sum(1); rs[s:e, 3] = (P2 * P2).sum(1)
            rs[s:e, 4] = (xp.minimum(raw, 0.) ** 2).reshape(h, self.n).sum(1); col += P2.sum(0)
            del P, raw, P2
        side = k.host(side); self._kres = (rs[:, 0], col, side)   # plan sums for start_rule.kappa_eta
        rm = xp.concatenate((rs[:, 0] - k.a, col - k.b)); em = float(xp.linalg.norm(rm)) / self.abnorm
        sums = [float(x) for x in k.host(rs.sum(0))]
        ww = scale * W; res = side - self.rhs
        viol = np.where(self.le, np.maximum(res, 0), res)
        sign2 = float(np.sum(np.where(self.le, np.minimum(ww, 0), 0) ** 2)); comp2 = float(np.sum(np.where(self.le, ww * res, 0) ** 2))
        dobj = -scale * float(k.a @ en.a + k.b @ en.b) - float(self.rhs @ ww)
        es = float(np.linalg.norm(viol)) / (1 + float(np.linalg.norm(self.rhs)))
        ep = max(em, es); ed = max(np.sqrt(sums[4]), np.sqrt(sign2)) / (1 + self.cost_norm)
        po = sums[1]; eg = abs(po - dobj) / (1 + abs(po) + abs(dobj))
        return dict(pobj=po, dobj=dobj, eta_p=ep, eta_d=ed, eta_g=eg, eta_max=max(ep, ed, eg), complementarity_l2=np.sqrt(sums[2] + comp2))


def release(f):
    """Drop the fused-kernel arrays (C copies, C^T, base, D) before Phase II."""
    for key in ('C', 'CT', 'E', 'ET', 'D', 'rs', 'col'):
        if hasattr(f, key): setattr(f, key, None)
    if f.gpu:
        import cupy as cp
        cp.get_default_memory_pool().free_all_blocks()


def install(en):
    f = ((FastScalar if len(en.k.rows) <= SCALAR_UNROLLED else FastScalarN) if kind(en) == 'scalar' else Fast)(en); en.fast_side = f
    en.step = types.MethodType(lambda self, deadline: f.step(deadline), en)
    return f
