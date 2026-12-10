"""Reduced BPPA engine for unbounded LCOT.
"""
"""Reduced BPPA for LCOT without capacity bounds.

Route: Phase I -> zero screening -> joint BPPA on the free set F
(every row in one KL proximal step, geometric rho) -> certificate (+ repair). No LP solver.

Model, evaluator sign: S = C + alpha + beta + xr_i (V_j - X_i) + sum_r w_r D_r; le multipliers >= 0.
Rows supported: up to RMAX scalar rows (dense / cost / outer factors) and at most one rowwise row
(V column, X column, eq or le, any rhs).

Proximal step at weight rho, centre x (log q):  x+ = exp(q - c/rho - A^T u) with u = (ua, ub, ux, uv)
the step's multipliers (dual / rho), A^T u = ua_i + ub_j + ux_i G_e + uv.D_e, G_e = V_j - X_i.
The step minimises Phi(u) = sum_e x+_e + a.ua + b.ub + rx.ux + rv.uv (le blocks u >= 0) by damped
Newton: H = J^T diag(x) J, J_e = [e_i, e_j, G_e e_i, D_e].
  - Row-local block (ua_i, ux_i) eliminated per row (2x2, 1x1 without a rowwise row / inactive le).
  - PCG on the Schur complement in (ub, uv), Jacobi preconditioner, gauge directions projected out
    (ub = 1; ub = V when the rowwise row is an active equality with X = 0). Without scalar rows and
    with a forest-like active graph (entries P >= KEEP a_i, no more edges than vertices) the active-entry
    Schur matrix is factorised instead (host SuperLU, little fill) and its solution is the direction.
  - Armijo line search, trust region |Delta(A^T u)_e| <= TRUST.
  - GPU: fused raw kernels; row sums are segmented (F sorted by row); column sums segmented through the
    CSC permutation (fixed order, no atomics: run-to-run identical paths).
Outer: rho <- max(RHO_FLOOR, rho * DECAY); inner tolerance THETA * last eta_max (projected relative
residual); certificate = dense FP64 statistics over all m*n entries with P = 0 off F (equal to the
benchmark evaluator to rounding); repair: entries off F with S < -REPAIR rejoin F.
"""
import time
import numpy as np

TAU = 1e-3          # screen: fix P = 0 when S > TAU (normalised cost) ...
DELTA = 1e30        # ... and P < DELTA a_i b_j (1e30: S > TAU alone)
TAU_RW = 1e-5       # screen threshold instead of TAU when the rowwise row is an inequality with nonzero rhs
SEED = 2
DECAY = 0.5
RHO_FLOOR = 1e-12
INNER_NORM = True   # inner stop on the eta_p-like norm residual instead of the max relative residual
THETA = 0.5         # inner target: THETA x last eta_max
NEWTON_MAX = 60
PCG_CHECK = 10
TRUST = 30.
RIDGE = 1e-12
REPAIR = 1e-12
NEW_LOG = -30.
DIRECT_RIDGE = 1e-12  # relative ridge on diag(col) in the direct factor (damps the split-component null modes)
DIRECT_MINSTEP = 0     # > 0: a direct direction cut below this trust step is redone with PCG
DIRECT_REFINE = 0   # > 0: PCG iterations on the exact Schur operator preconditioned by the direct solve
PRICE_ROW = 16      # partial pricing: per row at most the PRICE_ROW most negative entries join F (0: all)
SEG_MIN = 0          # column sums by atomics only for nF <= SEG_MIN (0: always segmented, deterministic)
KEEP = 1e-10        # direct solve: coupling restricted to entries with P >= KEEP a_i
LU_REFRESH = -1     # < 0: direct solve at every Newton step; >= 0: reuse the LU as PCG preconditioner, refactorise when PCG needs more iterations than this
# refactorise the LU preconditioner when PCG needs more iterations than this
LU_PER_STEP = False # refactorise at the first Newton step of every outer step
DIRECT_DEVICE = False  # direct Schur solve on the device (cusolver QR) instead of host SuperLU
BW_FRAC = 0.1      # banded active Schur graph (RCM bandwidth <= BW_FRAC n): sparse LU as well
LU_FILL_MAX = 30.   # a factorisation with fill > LU_FILL_MAX x nnz(S) switches the run to PCG
CPU_KERNELS = True  # CPU: fused one-thread C++ kernels (engine_cpu.cpp) instead of numpy passes
MAX_STEPS = 80
FEAS = 8            # feasibility seeds: per row and per column the FEAS entries that decrease each scalar row most
PRICE_EVERY = 1     # dense pricing (entries off F with S < -REPAIR rejoin F) after every PRICE_EVERY steps; 0: only at certificates
LOGCAP = 60.        # after pricing, rho >= |S_min| / LOGCAP (new entries start at log(a_i b_j) + NEW_LOG)
SHRINK = 1e-3       # below rho SHRINK_RHO, pricing drops F entries with S > SHRINK and P < 1e-14 a_i (0: never)
SHRINK_RHO = 1e-3
SWEEP_FIRST = True  # Sweeps while they contract, then Newton/Schur
SWEEP_MAX = 30
RATE = 0.9
ROOT_IT = 2
COST_AWARE = True
W_PLAN = 2          # work units (passes over F) of one plan evaluation; a sweep = (2 ROOT_IT + 1) plans
W_NEWTON = 4        # fixed part of one Newton step; + 1 per PCG iteration (a direct solve counts 1) + W_PLAN per line-search evaluation
STICKY = True
DECAY_SLOW = 0.7
NQ_SLOW = 2
SW_FAST = 2
SINKHORN0 = 2       # log-domain Sinkhorn sweeps before Newton in every step
RETREATS = 3        # failed inner (err > INNER_FAIL x tol): restore and retry at the geometric-midpoint rho
INNER_FAIL = 100.
FAIL_GO = False     # reject rule: a failed step is never kept (see REJECT)
REJECT = True       # failed inner (non-finite, err > INNER_FAIL x tol or NEWTON_MAX reached): restore the
                    # previous point and redo the step with rho x RETREAT_FACTOR (at most RETREATS times)
RETREAT_FACTOR = 3.
WIT = 8             # entropic min-<D,P> witness per scalar 'le' row: its WIT largest entries per row join F
WIT_SWEEPS = 10      # sweeps per eps level
WIT_SLACK = 1e-3    # witness only for rows whose Phase-I value is within WIT_SLACK (1 + |rhs|) of rhs or above it
WIT_LEVELS = (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4)
QADAPT = 0          # > 0: rho / Q_FAST, or rho / Q_SLOW after a step with more than QADAPT Newton steps; 0: DECAY
Q_FAST, Q_SLOW = 4., 2.
BLOCK = 256
TIMES = {}
KTIMES = {}       # CPU kernel seconds by name
SCREEN_TIMING = True   # sub-timers of the screen (device synchronised; instrumentation only)
SCREEN_FAST = True     # fused identification kernels (screen_fast.py); False = frozen implementation
DENSE_PC = True    # Schur PCG preconditioned by a dense Cholesky factor of the active-entry Schur matrix
DENSE_N = 16384     # ... used when n <= DENSE_N
DPC_DENSITY = 0.02  # ... and F holds at least this fraction of all m n entries (O(n^3) factor amortised by O(|F|) matvecs)
DPC_KEEP = 1e-10    # active entries for the factor: P >= DPC_KEEP a_i
DPC_REFRESH = 10    # refactorise when the last preconditioned PCG needed more iterations than this
DPC_MAX = 50
DPC_LAZY = True     # start with Jacobi; switch to the dense factor once a Jacobi PCG solve hits PCG_MAX unconverged
DPC_FP32 = True    # build and factor S~ in single precision (preconditioner only; PCG stays FP64)
DPC_DENSE_T = 1e8   # pair count sum_i cnt_i^2 above which S~ is built by a dense Y^T Y product instead of SpGEMM

KSRC = r'''
extern "C" __global__ void pcomp(long long nF,int R,int hasG,const int* Fi,const int* Fj,const double* base,
 const double* ua,const double* ub,const double* ux,const double* uv,const double* G,const double* D,double* P){
 long long e=blockIdx.x*(long long)blockDim.x+threadIdx.x;if(e>=nF)return;int i=Fi[e];
 double z=base[e]-ua[i]-ub[Fj[e]];if(hasG)z-=ux[i]*G[e];
 for(int k=0;k<R;k++)z-=uv[k]*D[(long long)k*nF+e];P[e]=exp(fmin(z,700.));
}
extern "C" __global__ void dz(long long nF,int R,int hasG,const int* Fi,const int* Fj,const double* da,
 const double* db,const double* dx,const double* dv,const double* G,const double* D,double* out){
 __shared__ double sh[256];int t=threadIdx.x;long long e=blockIdx.x*(long long)blockDim.x+t;double v=0.;
 if(e<nF){int i=Fi[e];double z=da[i]+db[Fj[e]];if(hasG)z+=dx[i]*G[e];for(int k=0;k<R;k++)z+=dv[k]*D[(long long)k*nF+e];v=fabs(z);}
 sh[t]=v;__syncthreads();for(int s=128;s;s>>=1){if(t<s)sh[t]=fmax(sh[t],sh[t+s]);__syncthreads();}
 if(!t){unsigned long long* o=(unsigned long long*)out;unsigned long long old=*o,as;
  do{as=old;if(__longlong_as_double(as)>=sh[0])break;old=atomicCAS(o,as,__double_as_longlong(sh[0]));}while(old!=as);}
}
extern "C" __global__ void tcomp(long long nF,int R,const int* Fj,const double* P,const double* D,const double* yb,
 const double* yv,double* t){
 long long e=blockIdx.x*(long long)blockDim.x+threadIdx.x;if(e>=nF)return;
 double s=yb[Fj[e]];for(int k=0;k<R;k++)s+=yv[k]*D[(long long)k*nF+e];t[e]=P[e]*s;
}
extern "C" __global__ void t2comp(long long nF,int hasG,const int* Fi,const double* P,const double* G,
 const double* z0,const double* z1,double* t){
 long long e=blockIdx.x*(long long)blockDim.x+threadIdx.x;if(e>=nF)return;int i=Fi[e];
 double s=z0[i];if(hasG)s+=z1[i]*G[e];t[e]-=P[e]*s;
}
#define NEG_INF __longlong_as_double(0xfff0000000000000ULL)
extern "C" __global__ void seglse(const double* x,const long long* ptr,const int* perm,int useperm,int nseg,double* out){
 int w=(blockIdx.x*blockDim.x+threadIdx.x)>>5,l=threadIdx.x&31;if(w>=nseg)return;
 double mx=NEG_INF,s=0.;
 for(long long e=ptr[w]+l;e<ptr[w+1];e+=32){double v=x[useperm?perm[e]:e];if(v==NEG_INF)continue;
  if(v>mx){s=s*exp(mx-v)+1.;mx=v;}else s+=exp(v-mx);}
 for(int o=16;o;o>>=1){double m2=__shfl_down_sync(0xffffffff,mx,o),s2=__shfl_down_sync(0xffffffff,s,o);
  double m=fmax(mx,m2);s=(s>0?s*exp(mx-m):0.)+(s2>0?s2*exp(m2-m):0.);mx=m;}
 if(!l)out[w]=s>0?mx+log(s):NEG_INF;
}
// diag(S) helper: q_e = P_e^2 (i11_i + 2 i12_i G_e + i22_i G_e^2)
extern "C" __global__ void quadk(long long nF,int hasG,const int* Fi,const double* P,const double* G,
 const double* i11,const double* i12,const double* i22,double* out){
 long long e=blockIdx.x*(long long)blockDim.x+threadIdx.x;if(e>=nF)return;int i=Fi[e];double p=P[e];
 double v=i11[i];if(hasG){double g=G[e];v+=2*i12[i]*g+i22[i]*g*g;}out[e]=p*p*v;
}
// rhs helper: t_e = P_e (z0_i + z1_i G_e)
extern "C" __global__ void lmap(long long nF,int hasG,const int* Fi,const double* P,const double* G,
 const double* z0,const double* z1,double* out){
 long long e=blockIdx.x*(long long)blockDim.x+threadIdx.x;if(e>=nF)return;int i=Fi[e];
 double v=z0[i];if(hasG)v+=z1[i]*G[e];out[e]=P[e]*v;
}
extern "C" __global__ void scatadd(long long nF,const int* idx,const double* x,double* out){
 long long e=blockIdx.x*(long long)blockDim.x+threadIdx.x;if(e<nF)atomicAdd(out+idx[e],x[e]);
}
extern "C" __global__ void segsum(const double* x,const long long* ptr,const int* perm,int useperm,int nseg,double* out){
 int w=(blockIdx.x*blockDim.x+threadIdx.x)>>5,l=threadIdx.x&31;if(w>=nseg)return;
 double s=0.;for(long long e=ptr[w]+l;e<ptr[w+1];e+=32)s+=x[useperm?perm[e]:e];
 for(int o=16;o;o>>=1)s+=__shfl_down_sync(0xffffffff,s,o);
 if(!l)out[w]=s;
}
'''
_K = None


KNAMES = ('pcomp', 'dz', 'tcomp', 't2comp', 'segsum', 'seglse', 'scatadd', 'quadk', 'lmap')
CNAMES = ('stat', 'sx', 'quadcol', 'sval', 'lsefast', 'wsweep', 'wvalue')     # CPU-only fused row passes (engine_cpu.cpp)
_KC = None


def _cpu_kernels():
    """engine_cpu.cpp (one thread), called like the CUDA kernels: K(grid, block, args); grid and block ignored."""
    import ctypes
    from pathlib import Path
    from native_library import load_native

    source = Path(__file__).with_name('engine_cpu.cpp')
    L = load_native(source, 'lcot-side-m4', 'engine_cpu', ['-march=native', '-fopenmp-simd', '-fno-math-errno', '-fno-trapping-math', '-fPIC', '-shared'])
    L.price.restype = ctypes.c_longlong; L.stat.restype = ctypes.c_longlong; L.wvalue.restype = ctypes.c_double
    global _LC; _LC = L
    def conv(a):
        if isinstance(a, np.ndarray):
            assert a.flags.c_contiguous; return ctypes.c_void_p(a.ctypes.data)
        if isinstance(a, np.int64): return ctypes.c_longlong(int(a))
        if isinstance(a, np.int32): return ctypes.c_int(int(a))
        if isinstance(a, float): return ctypes.c_double(a)
        raise TypeError(type(a))
    def wrap(k, f):
        def call(grid, block, args):
            t = time.monotonic(); r = f(*[conv(a) for a in args]); KTIMES[k] = KTIMES.get(k, 0.) + time.monotonic() - t
            return r
        return call
    return {k: wrap(k, getattr(L, k)) for k in KNAMES + CNAMES}


_LC = None


def _cpu_lib():
    if _LC is None: _kern(np)
    return _LC


def _kern(xp):
    global _K, _KC
    if xp is np:
        if _KC is None: _KC = _cpu_kernels()
        return _KC
    if _K is None:
        mod = xp.RawModule(code=KSRC, options=('--std=c++11',))
        _K = {k: mod.get_function(k) for k in KNAMES}
    return _K


def _h(x):
    return x.get() if hasattr(x, 'get') else x


def _tick(xp):
    if xp is not np: xp.cuda.Device().synchronize()
    return time.monotonic()


def _acc(key, t0, xp):
    TIMES[key] = TIMES.get(key, 0.) + _tick(xp) - t0


class Model:
    """Normalised data of the problem on the device: C (dense or rank-one), scalar rows D_r (dense or
    rank-one), one rowwise row (V, X, rhs, sense). All cost-like quantities divided by cmax."""
    def __init__(self, pb, xp, reuse=None):
        from lcot_bench.model import Cost
        m, n = pb.shape; self.m, self.n, self.xp = m, n, xp
        self.a = xp.asarray(pb.a); self.b = xp.asarray(pb.b)
        self.abnorm = 1 + float(xp.linalg.norm(xp.concatenate((self.a, self.b))))
        cost = pb.cost; self.Cf = None; self.C = None
        if cost.kind == 'outer':
            mult = float(cost.data.get('multiplier', 1.)) / cost.scale
            f = xp.asarray(cost.data['f'], dtype=float) * mult; g = xp.asarray(cost.data['g'], dtype=float)
            self.cmax = float(xp.abs(f).max() * xp.abs(g).max()); self.Cf = (f / self.cmax, g)
            self.cost_norm = float(xp.linalg.norm(f) * xp.linalg.norm(g))
        elif reuse is not None:
            self.C, self.cmax = reuse[0], reuse[1]; self.cost_norm = float(xp.linalg.norm(self.C)) * self.cmax
        else:
            C = xp.empty((m, n))
            import devgen; devgen.fill(C, cost, xp, 512)          # device generation (bitwise equal)
            self.cmax = float(xp.abs(C).max()); C /= self.cmax; self.C = C
            self.cost_norm = float(xp.linalg.norm(C)) * self.cmax
        self.layout = []; self.scal = []; self.rw = None
        for k, r in enumerate(pb.rows):
            if r.sense not in ('eq', 'le'): raise NotImplementedError(r.sense)
            if r.kind == 'rowwise':
                assert self.rw is None, 'one rowwise row'
                V = np.asarray(r.data['V']); X = np.asarray(r.data['X']); assert V.shape[1] == 1
                self.rw = dict(owner=k, le=r.sense == 'le', V=xp.asarray(V[:, 0], dtype=float),
                               X=xp.asarray(X[:, 0], dtype=float), rhs=xp.asarray(r.rhs, dtype=float))
                self.rw['X0'] = not np.any(X); self.layout.append(('rw', k))
                continue
            assert r.kind in ('cost', 'dense') and len(r.rhs) == 1
            unit = dict(owner=k, le=r.sense == 'le', rhs=float(r.rhs[0]))
            if r.kind == 'cost' and r.data['cost']['kind'] == 'outer':
                c = Cost(**r.data['cost']); mr = float(c.data.get('multiplier', 1.)) / c.scale
                unit['f'] = (xp.asarray(c.data['f'], dtype=float) * mr, xp.asarray(c.data['g'], dtype=float))
            elif reuse is not None and reuse[2] is not None and len(reuse[2]) > len(self.scal):
                unit['M'] = reuse[2][len(self.scal)]
            else:
                M = xp.empty((m, n))
                if r.kind == 'cost':
                    import devgen; devgen.fill(M, Cost(**r.data['cost']), xp, 512)   # device generation
                else:
                    for s in range(0, m, 512):
                        e = min(m, s + 512); M[s:e] = xp.asarray(r.data['M'][0][s:e])
                unit['M'] = M
            self.scal.append(unit); self.layout.append(('s', len(self.scal) - 1))
        self.R = len(self.scal)
        self.rv = np.array([u['rhs'] for u in self.scal]); self.lev = np.array([u['le'] for u in self.scal], bool)

    # blocks of rows s:e (normalised cost; side rows in their own units)
    def Cb(self, s, e):
        return self.Cf[0][s:e, None] * self.Cf[1][None, :] if self.Cf is not None else self.C[s:e]

    def Db(self, r, s, e):
        u = self.scal[r]
        return u['f'][0][s:e, None] * u['f'][1][None, :] if 'f' in u else u['M'][s:e]

    def Gb(self, s, e):
        return self.rw['V'][None, :] - self.rw['X'][s:e, None]

    def S(self, s, e, A, B, XR, W):
        """Reduced cost (normalised units) on rows s:e; duals normalised by cmax."""
        out = self.Cb(s, e) + A[s:e, None] + B[None, :]
        if self.rw is not None: out = out + XR[s:e, None] * self.Gb(s, e)
        for r in range(self.R): out = out + float(W[r]) * self.Db(r, s, e)
        return out

    def price_cpu(self, A, B, XR, W, rptr, Fj, thr):
        """C++ dense pass (engine_cpu.price): entries off F with S < thr (keys, values), min S, sum min(S,0)^2."""
        import ctypes
        L = _cpu_lib(); vp = lambda a: ctypes.c_void_p(a.ctypes.data) if a is not None else ctypes.c_void_p(0)
        Mp = np.array([u['M'].ctypes.data if 'M' in u else 0 for u in self.scal] or [0], dtype=np.int64)
        fp = np.array([u['f'][0].ctypes.data if 'f' in u else 0 for u in self.scal] or [0], dtype=np.int64)
        gp = np.array([u['f'][1].ctypes.data if 'f' in u else 0 for u in self.scal] or [0], dtype=np.int64)
        Wa = np.ascontiguousarray(W, dtype=float) if self.R else np.zeros(1)
        rw = self.rw; z1 = np.zeros(1)
        C = self.C; cf, cg = self.Cf if self.Cf is not None else (None, None)
        assert all(a.flags.c_contiguous for a in [x for x in (C, cf, cg) if x is not None] +
                   [u['M'] for u in self.scal if 'M' in u] + [f for u in self.scal if 'f' in u for f in u['f']])
        cap = 1 << 16
        while True:
            keys = np.empty(cap, np.int64); vals = np.empty(cap); smin = ctypes.c_double(0.); neg2 = ctypes.c_double(0.)
            cnt = L.price(ctypes.c_int(self.m), ctypes.c_int(self.n), vp(C), vp(cf), vp(cg), ctypes.c_int(self.R), vp(Mp), vp(fp), vp(gp),
                          vp(Wa), ctypes.c_int(rw is not None), vp(rw['V'] if rw else z1), vp(rw['X'] if rw else z1),
                          vp(np.ascontiguousarray(XR)), vp(np.ascontiguousarray(A)), vp(np.ascontiguousarray(B)), vp(rptr), vp(Fj),
                          ctypes.c_double(thr), vp(keys), vp(vals), ctypes.c_longlong(cap), ctypes.byref(smin), ctypes.byref(neg2))
            if cnt <= cap: return keys[:cnt], vals[:cnt], smin.value, neg2.value
            cap = int(cnt)

    def entries(self, Fi, Fj):
        xp = self.xp
        c = self.Cf[0][Fi] * self.Cf[1][Fj] if self.Cf is not None else self.C[Fi, Fj]
        D = xp.stack([(u['f'][0][Fi] * u['f'][1][Fj]) if 'f' in u else u['M'][Fi, Fj] for u in self.scal]) if self.R \
            else xp.zeros((1, Fi.size))
        G = (self.rw['V'][Fj] - self.rw['X'][Fi]) if self.rw is not None else xp.zeros(1)
        return c, D, G


def witness_keys(d, P=None, info=None, dense_rows=None):
    """Feasibility witness: for every scalar 'le' row an entropic min-<D,P> plan with the marginals
    (log-domain Sinkhorn on exp(-D/eps), eps = level x max|D| for the levels WIT_LEVELS, WIT_SWEEPS sweeps each,
    stopping at the first level with <D,P> <= rhs); its WIT largest entries per row. Returns a list of key arrays."""
    xp = d.xp; m, n = d.m, d.n; out = []; la, lb = xp.log(d.a), xp.log(d.b)
    cpu = xp is np and CPU_KERNELS
    for r, u in enumerate(d.scal):
        if not u['le']: continue
        t_w = time.monotonic(); rec = dict(row=r, rhs=u['rhs'])
        if P is not None:
            # lazy witness: a row slack at the Phase-I plan beyond WIT_SLACK needs no witness
            vP = float(xp.vdot(P.ravel(), u['M'].ravel())) if 'M' in u else \
                sum(float((P[s:min(m, s + 512)] * d.Db(r, s, min(m, s + 512))).sum()) for s in range(0, m, 512))
            rec['phase1'] = vP
            if u['rhs'] - vP > WIT_SLACK * (1 + abs(u['rhs'])):
                rec['ran'] = False
                if info is not None: info.append(rec)
                continue
        if SCREEN_FAST:
            import screen_fast as sf
            dn = 'M' in u and isinstance(u['M'], xp.ndarray) or dense_rows is not None and dense_rows[r] is not None
            if dn or sf.device_free(xp) > 3 * m * n * 8:
                D = dense_rows[r] if dense_rows is not None and dense_rows[r] is not None else sf.dense_row(d, r, xp)
                kk = sf.witness_dense(xp, D, la, lb, u['rhs'], WIT_LEVELS, WIT_SWEEPS, WIT, lib=_cpu_lib() if xp is np else None, rec=rec)
                del D
                if kk is not None: out.append(kk)
                if xp is not np: xp.cuda.Device().synchronize()
                rec.update(ran=True, seconds=time.monotonic() - t_w)
                if info is not None: info.append(rec)
                continue
        dmax = max(float(xp.abs(d.Db(r, s, min(m, s + 512))).max()) for s in range(0, m, 512))
        if dmax == 0: continue
        f = xp.zeros(m); g = xp.zeros(n); rec['levels'] = 0
        dense = cpu and 'M' in u
        for lev in WIT_LEVELS:
            eps = lev * dmax; rec['levels'] += 1
            if dense:
                K = _kern(xp)
                for it in range(WIT_SWEEPS): K['wsweep'](None, None, (np.int32(m), np.int32(n), u['M'], float(eps), la, lb, f, g))
                if K['wvalue'](None, None, (np.int32(m), np.int32(n), u['M'], float(eps), f, g)) <= u['rhs']: break
                continue
            for it in range(WIT_SWEEPS):
                for s in range(0, m, 512):
                    e = min(m, s + 512); Z = g[None, :] - d.Db(r, s, e) / eps; mx = Z.max(1)
                    f[s:e] = la[s:e] - mx - xp.log(xp.exp(Z - mx[:, None]).sum(1))
                cmx = xp.full(n, -xp.inf); csum = xp.zeros(n)
                for s in range(0, m, 512):
                    e = min(m, s + 512); Z = f[s:e, None] - d.Db(r, s, e) / eps; bm = Z.max(0)
                    nm = xp.maximum(cmx, bm); csum = csum * xp.exp(cmx - nm) + xp.exp(Z - nm[None, :]).sum(0); cmx = nm
                g = lb - cmx - xp.log(csum)
            val = 0.
            for s in range(0, m, 512):
                e = min(m, s + 512); Db = d.Db(r, s, e); val += float((xp.exp(f[s:e, None] + g[None, :] - Db / eps) * Db).sum())
            if val <= u['rhs']: break
        for s in range(0, m, 512):
            e = min(m, s + 512); Z = f[s:e, None] + g[None, :] - d.Db(r, s, e) / eps
            idx = xp.argpartition(-Z, WIT - 1, axis=1)[:, :WIT]
            out.append((xp.arange(s, e, dtype=xp.int64)[:, None] * n + idx).ravel())
        rec.update(ran=True, seconds=time.monotonic() - t_w)
        if info is not None: info.append(rec)
    return out


GATE_F = 0.30       # Phase-I switch gate: from eta <= 1e-3, switch once the sampled screen keeps <= GATE_F
GATE_BLOCKS = 8     # ... of all entries, estimated on GATE_BLOCKS evenly spaced blocks of GATE_ROWS rows
GATE_ROWS = 128
SWITCH_MIN = 1e-5   # ... at the latest at this eta
GATE_WIN = 5        # ... or when the sampled fraction fell by less than (1 - GATE_FLAT) over the last GATE_WIN checks
GATE_FLAT = 0.95


def screen_fraction(d, point):
    """Sampled screen fraction: share of entries with S <= tau (the FreeSet screen) on GATE_BLOCKS evenly spaced blocks."""
    xp = d.xp; m = d.m; cm = d.cmax; hasG = d.rw is not None
    A = xp.asarray(point['alpha']) / cm; B = xp.asarray(point['beta']) / cm
    XR = xp.asarray(point['w'][d.rw['owner']]).ravel() / cm if hasG else xp.zeros(m)
    W = np.array([float(_h(xp.asarray(point['w'][u['owner']])).ravel()[0]) for u in d.scal]) / cm
    tau = TAU_RW if hasG and d.rw['le'] and bool(xp.any(d.rw['rhs'] != 0)) else TAU
    keep = tot = 0
    for k in range(GATE_BLOCKS):
        s = (k * m) // GATE_BLOCKS; e = min(m, s + GATE_ROWS); S = d.S(s, e, A, B, XR, W)
        keep += int((S <= tau).sum()); tot += int(S.size); del S
    return keep / tot


class FreeSet:
    """F (sorted by row, int32 indices) and the joint proximal BPPA with the Schur-Newton inner."""
    def __init__(self, model, point, rho, gpu):
        self.d = d = model; xp = self.xp = d.xp; self.gpu = gpu; self.fused = gpu or CPU_KERNELS; m, n = self.m, self.n = d.m, d.n
        cm = d.cmax; self.hasG = d.rw is not None
        P = xp.asarray(point.pop('P'))
        A = xp.asarray(point['alpha']) / cm; B = xp.asarray(point['beta']) / cm
        XR = xp.asarray(point['w'][d.rw['owner']]).ravel() / cm if self.hasG else xp.zeros(m)
        W = np.array([float(_h(xp.asarray(point['w'][u['owner']])).ravel()[0]) for u in d.scal]) / cm
        t0 = time.monotonic(); keys = []; ST = self.screen_times = {}; lap = [_tick(xp)]
        def mark(k_):
            if not SCREEN_TIMING: return
            t_ = _tick(xp); ST[k_] = ST.get(k_, 0.) + t_ - lap[0]; lap[0] = t_
        tau = TAU_RW if self.hasG and d.rw['le'] and bool(xp.any(d.rw['rhs'] != 0)) else TAU; self.tau = tau
        colmin = xp.full(n, xp.inf); colarg = xp.zeros(n, dtype=xp.int64); feas_col = {}
        fast = SCREEN_FAST; Dd = [None] * d.R
        if fast:
            # Fast screening (as in engine_cap): dense side rows once, data-only feasibility seeds by one
            # row/column top-K pass, row seeds by a top-K kernel instead of argpartition
            import screen_fast as sf; L_ = _cpu_lib() if xp is np else None
            for r in range(d.R):
                u_ = d.scal[r]
                if 'M' in u_ and isinstance(u_['M'], xp.ndarray): Dd[r] = u_['M']
            need = sum(m * n * 8 for r in range(d.R) if Dd[r] is None)
            if need and sf.device_free(xp) > need + 2 ** 30 + 64 * BLOCK * n * 8:
                for r in range(d.R):
                    if Dd[r] is None: Dd[r] = sf.dense_row(d, r, xp)
            fast = all(x_ is not None for x_ in Dd)
            if fast:
                for r in range(d.R if FEAS else 0):
                    for sg in ((1.,) if d.lev[r] else (1., -1.)):
                        K2 = min(FEAS, n); idx = sf.rowtopk(xp, Dd[r], K2, xs=sg, lib=L_)
                        keys.append((xp.arange(m, dtype=xp.int64)[:, None] * n + idx.astype(xp.int64)).ravel())
                        feas_col[r, sg] = (None, sf.coltopk(xp, Dd[r], sg, min(FEAS, m), lib=L_) // n)
            else: Dd = [None] * d.R
            mark('feas')
        for s in range(0, m, BLOCK):
            e = min(m, s + BLOCK); S = d.S(s, e, A, B, XR, W); mark('S')
            keep = ~((S > tau) & (P[s:e] < DELTA * d.a[s:e, None] * d.b[None, :])); ix = xp.arange(e - s)[:, None]; mark('mask')
            groups = [None] + [(r, sg) for r in range(d.R) for sg in (1., -1.)] + ([('G', sg) for sg in (1., -1.)] if self.hasG else [])
            if fast:
                rows_ = xp.arange(e - s, dtype=xp.int64)[:, None]
                for gsel in groups:
                    if gsel is None: idx = sf.rowtopk(xp, S, SEED, lib=L_)
                    else:
                        co = d.Gb(s, e) if gsel[0] == 'G' else Dd[gsel[0]][s:e]
                        idx = sf.rowtopk(xp, S, SEED, co=co, msgn=gsel[1], lib=L_)
                    ok = idx >= 0; keep[xp.broadcast_to(rows_, idx.shape)[ok], idx[ok]] = True
                groups = ()
            for gsel in groups:
                if gsel is None: Sg = S
                else:
                    co = d.Gb(s, e) if gsel[0] == 'G' else d.Db(gsel[0], s, e)
                    Sg = xp.where(gsel[1] * co > 0, S, xp.inf)
                idx = xp.argpartition(Sg, SEED - 1, axis=1)[:, :SEED]; ok = xp.isfinite(Sg[ix, idx])
                keep[ix.repeat(SEED, 1)[ok], idx[ok]] = True
            mark('seeds')
            cmn = S.min(0); ca = S.argmin(0) + s; better = cmn < colmin
            colmin = xp.where(better, cmn, colmin); colarg = xp.where(better, ca, colarg); mark('colmin')
            # feasibility seeds: F keeps a witness of every scalar row (le: smallest D; eq: both ends)
            for r in (range(d.R if FEAS else 0) if not fast else ()):
                Db = d.Db(r, s, e)
                for sg in ((1.,) if d.lev[r] else (1., -1.)):
                    K2 = min(FEAS, n); idx = xp.argpartition(sg * Db, K2 - 1, axis=1)[:, :K2]; keep[ix.repeat(K2, 1), idx] = True
                    kk = min(FEAS, e - s); ci = xp.argpartition(sg * Db, kk - 1, axis=0)[:kk]
                    cv = xp.take_along_axis(sg * Db, ci, 0); ci = ci + s
                    if (r, sg) in feas_col:
                        pv, pi = feas_col[r, sg]; cv = xp.concatenate((pv, cv)); ci = xp.concatenate((pi, ci))
                        if cv.shape[0] > FEAS:
                            o = xp.argpartition(cv, FEAS - 1, axis=0)[:FEAS]; cv = xp.take_along_axis(cv, o, 0); ci = xp.take_along_axis(ci, o, 0)
                    feas_col[r, sg] = (cv, ci)
            mark('feas')
            i, j = xp.nonzero(keep); keys.append((i + s).astype(xp.int64) * n + j); mark('compact')
        keys.append(colarg.astype(xp.int64) * n + xp.arange(n))
        for ca2 in (v[1] for v in feas_col.values()): keys.append((ca2.astype(xp.int64) * n + xp.arange(n)[None, :]).ravel())
        self.witness = []
        if WIT: keys += witness_keys(d, P, self.witness, dense_rows=Dd)
        del Dd; mark('witness')
        keys = xp.unique(xp.concatenate(keys)); mark('unique')
        Pk = P.ravel()[keys]; del P
        q = xp.log(xp.maximum(Pk, d.a[keys // n] * d.b[keys % n] * np.exp(NEW_LOG))); del Pk; mark('q')
        self.set_keys(keys, q); del keys; mark('set_keys')
        if gpu: xp.get_default_memory_pool().free_all_blocks()
        self.screen_seconds = time.monotonic() - t0
        self.A, self.B, self.XR, self.W = A, B, XR, W; self.rho = self.rho0 = float(rho); self.it = 0; self.last = 1.

    def set_keys(self, keys, q):
        xp = self.xp; d = self.d; n = self.n
        self.Fi = (keys // n).astype(xp.int32); self.Fj = (keys % n).astype(xp.int32); self.q = q; self.nF = int(keys.size)
        self.c, self.D, self.G = d.entries(self.Fi, self.Fj)
        if SCREEN_FAST:                          # CPU counting sort (same arrays)
            import screen_fast as sf
            self.rptr, self.perm, self.cptr = sf.index_arrays(xp, self.Fi, self.Fj, self.m, n, _cpu_lib() if xp is np else None)
        else:
            self.rptr = xp.searchsorted(self.Fi, xp.arange(self.m + 1, dtype=xp.int32)).astype(xp.int64)
            self.perm = xp.argsort(self.Fj, kind='stable').astype(xp.int32)
            self.cptr = xp.searchsorted(self.Fj[self.perm], xp.arange(n + 1, dtype=xp.int32)).astype(xp.int64)
        self.big = self.nF > SEG_MIN; self.lu_pre = None

    def sfree(self, A, B, XR, W):
        """Reduced cost on F (normalised units)."""
        xp = self.xp; d = self.d
        if not self.gpu and CPU_KERNELS:
            out = np.empty(self.nF)
            _kern(xp)['sval'](None, None, (np.int32(self.m), np.int32(d.R), np.int32(self.hasG), self.rptr, self.Fj, self.c,
                                          np.ascontiguousarray(A), np.ascontiguousarray(B), np.ascontiguousarray(XR),
                                          np.ascontiguousarray(W, dtype=float) if d.R else np.zeros(1), self.G, self.D, out))
            return out
        S = self.c + A[self.Fi] + B[self.Fj]
        if self.hasG: S = S + XR[self.Fi] * self.G
        for r in range(d.R): S = S + float(W[r]) * self.D[r]
        return S

    def _insert(self, add, qa):
        """merge new keys into the row-sorted F; only the new entries are gathered. The arrays
        equal those of set_keys on the sorted union."""
        xp = self.xp; d = self.d; n = self.n
        o = np.argsort(add, kind='stable'); add = add[o]; qa = qa[o]
        pos = np.searchsorted(self.keys, add)
        Fi = (add // n).astype(np.int32); Fj = (add % n).astype(np.int32); c, D, G = d.entries(Fi, Fj)
        self.Fi = np.insert(self.Fi, pos, Fi); self.Fj = np.insert(self.Fj, pos, Fj); self.q = np.insert(self.q, pos, qa)
        self.c = np.insert(self.c, pos, c)
        self.D = np.ascontiguousarray(np.insert(self.D, pos, D, axis=1))     # R = 0: the (1, nF) zero placeholder
        if self.hasG: self.G = np.insert(self.G, pos, G)
        self.nF = int(self.Fi.size)
        import screen_fast as sf
        self.rptr, self.perm, self.cptr = sf.index_arrays(xp, self.Fi, self.Fj, self.m, n, _cpu_lib())
        self.big = self.nF > SEG_MIN; self.lu_pre = None

    def subset(self, live):
        """Drop entries of F (order kept): filter the per-entry arrays and remap perm instead of re-sorting."""
        xp = self.xp; n = self.n
        new = (xp.cumsum(live) - 1).astype(xp.int32); pl = live[self.perm]; self.perm = new[self.perm[pl]]
        self.Fi = self.Fi[live]; self.Fj = self.Fj[live]; self.q = self.q[live]; self.c = self.c[live]
        self.D = xp.ascontiguousarray(self.D[:, live]); self.G = self.G[live] if self.hasG else self.G
        self.nF = int(self.Fi.size)
        self.rptr = xp.searchsorted(self.Fi, xp.arange(self.m + 1, dtype=xp.int32)).astype(xp.int64)
        self.cptr = xp.searchsorted(self.Fj[self.perm], xp.arange(n + 1, dtype=xp.int32)).astype(xp.int64)
        self.big = self.nF > SEG_MIN; self.lu_pre = None

    @property
    def keys(self):
        return self.Fi.astype(self.xp.int64) * self.n + self.Fj

    # ---- reductions ---------------------------------------------------------------------------
    def rowsum(self, x):
        xp = self.xp
        if self.fused:
            out = xp.empty(self.m); K = _kern(xp)['segsum']
            K(((self.m * 32 + 255) // 256,), (256,), (xp.ascontiguousarray(x), self.rptr, self.perm, np.int32(0), np.int32(self.m), out)); return out
        return np.bincount(self.Fi, weights=x, minlength=self.m)

    def colsum(self, x):
        xp = self.xp
        if self.gpu and self.big:
            out = xp.empty(self.n); K = _kern(xp)['segsum']
            K(((self.n * 32 + 255) // 256,), (256,), (x, self.cptr, self.perm, np.int32(1), np.int32(self.n), out)); return out
        if self.fused:      # cupy.bincount is ~40 ms per call; one atomic kernel instead
            out = xp.zeros(self.n); _kern(xp)['scatadd'](((self.nF + 255) // 256,), (256,), (np.int64(self.nF), self.Fj, xp.ascontiguousarray(x), out))
            return out
        return np.bincount(self.Fj, weights=x, minlength=self.n)

    def lse(self, x, rows):
        xp = self.xp
        if not self.gpu and CPU_KERNELS:
            out = np.empty(self.m if rows else self.n)
            _kern(xp)['lsefast'](None, None, (np.int32(self.m), np.int32(self.n), np.int32(rows), self.rptr, self.Fj,
                                             np.ascontiguousarray(x), out))
            return out
        if self.fused:
            ns = self.m if rows else self.n; out = xp.empty(ns); K = _kern(xp)['seglse']
            K(((ns * 32 + 255) // 256,), (256,), (x, self.rptr if rows else self.cptr, self.perm, np.int32(0 if rows else 1), np.int32(ns), out))
            return out
        seg = self.Fi if rows else self.Fj; ns = self.m if rows else self.n
        mx = np.full(ns, -np.inf); np.maximum.at(mx, seg, x); mx = np.where(np.isfinite(mx), mx, 0.)
        return mx + np.log(np.bincount(seg, weights=np.exp(x - mx[seg]), minlength=ns) + 1e-300)

    def plan(self, base, ua, ub, ux, uv):
        xp = self.xp; d = self.d; R = d.R
        if self.fused:
            P = xp.empty(self.nF); K = _kern(xp)['pcomp']
            K(((self.nF + 255) // 256,), (256,), (np.int64(self.nF), np.int32(R), np.int32(self.hasG), self.Fi, self.Fj, base,
                                                   ua, ub, ux, xp.asarray(uv if R else np.zeros(1)), self.G, self.D, P))
            return P
        z = base - ua[self.Fi] - ub[self.Fj]
        if self.hasG: z = z - ux[self.Fi] * self.G
        for r in range(R): z = z - uv[r] * self.D[r]
        return np.exp(np.minimum(z, 700.))

    def plan4(self, base, ua, ub, ux, uv):
        """Shannon kernel: (z unused, P = exp(z), H = P, sum P)."""
        P = self.plan(base, ua, ub, ux, uv); return None, P, P, float(P.sum())

    # ---- one joint proximal step: unified inexact Newton-CG on the dual -----------------------------
    def step(self, tol):
        """Unified inner solver of one proximal step. Dual Phi_k(y), y = (alpha, beta, w), y scaled by 1/rho.
        Each inner iteration: (1) row-local elimination: one safeguarded local Newton step per row in alpha_i
        (jointly with w_i of a row-wise side row); (2) stop when the inner residual is <= tol; (3) one inexact
        Newton step on the remaining dual (beta, scalar w): Schur system by Jacobi-PCG, Eisenstat-Walker forcing
        term min(0.1, ||g||^(1/2)) floored at CG_FLOOR x tol, joint back substitution, Armijo backtracking.
        The same routine runs on all entries (early steps) and on the free set after identification."""
        xp = self.xp; d = self.d; m, n, R = self.m, self.n, d.R; rho = self.rho; hasG = self.hasG
        base = self.q - self.c / rho
        rw = d.rw; lex = bool(rw['le']) if hasG else False
        def scaled(A, B, XR, W):
            ua, ub = A / rho, B / rho; ux = XR / rho if hasG else xp.zeros(m); uv = W / rho
            if not SLACK:
                if hasG and lex: ux = xp.maximum(ux, 0.)
                uv = np.where(d.lev, np.maximum(uv, 0), uv)
            return ua, ub, ux, uv
        ar, br, rx, rv = d.a, d.b, (rw['rhs'] if hasG else None), d.rv
        def phi(sp, ua, ub, ux, uv):
            f = sp + float(ar @ ua) + float(br @ ub)
            if hasG: f += float(rx @ ux)
            if SLACK:
                sx, sv = slack_x(ux), slack_v(uv)
                return (f + float(rv @ uv) if R else f) + gamma_x * float(sx.sum()) + float(gamma_v @ sv)
            return f + float(rv @ uv) if R else f
        Dmx = np.array([float(xp.abs(self.D[r]).max()) + 1e-300 for r in range(R)]) if R else np.ones(0)
        Dmax = float(xp.abs(self.D).max()) if R else 1.; Gmax = float(xp.abs(self.G).max()) if hasG else 1.
        y0 = (self.A, self.B, self.XR, self.W.copy())
        ua, ub, ux, uv = scaled(*y0)
        if SLACK and SLACK_WARM_CLIP and not hasattr(self, '_sk') and __import__('slack_rule').enabled():
            # first reduced step after a slack Phase I. The slack at the warm start is
            # s0 * exp(-u0 / gamma); a negative Phase-I multiplier u0 inflates it far above the gap and stalls Newton.
            # Warm-start the inequality multipliers at their positive part (as after the frozen Phase I).
            if hasG and lex: ux = xp.maximum(ux, 0.)
            uv = np.where(d.lev, np.maximum(uv, 0), uv)
        if SLACK:
            row_le = xp.full(m if hasG else 0, lex, dtype=bool)
            # A zero coefficient row uses unit weight.
            gamma_x = 1. / Gmax if lex and GAMMA_RULE == 'scale' and Gmax > 0. else 1.
            gamma_v = np.ones(R)
            if GAMMA_RULE == 'scale':
                gamma_v[d.lev] = 1. / np.where(Dmx[d.lev] > 1e-300, Dmx[d.lev], 1.)
            gamma_x = gamma_x * GAMMA_FACTOR; gamma_v = gamma_v * GAMMA_FACTOR   # shared-factor experiment (default 1)
            vx = xp.zeros(row_le.size)
            vv = np.zeros(R)
            if lex or d.lev.any():
                # CuPy lacks minimum.reduceat. Use the NumPy setup reduction once per step.
                rptr = _h(self.rptr)
                nonempty = rptr[1:] > rptr[:-1]
                starts = rptr[:-1][nonempty]
                if lex:
                    # Empty rows contribute zero to the scale bound.
                    live_rows = xp.asarray(nonempty)
                    vx[:] = rx
                    vx[live_rows] -= ar[live_rows] * xp.asarray(np.minimum.reduceat(_h(self.G), starts))
                    vx = xp.maximum(vx, 1e-12 * (1. + xp.abs(rx)))
                if d.lev.any():
                    ar_nonempty = _h(ar)[nonempty]
                    for r in np.flatnonzero(d.lev):
                        vv[r] = max(rv[r] - ar_nonempty @ np.minimum.reduceat(_h(self.D[r]), starts),
                                    1e-12 * (1. + abs(rv[r])))
            if not hasattr(self, '_sk'):
                skx, skv = xp.zeros_like(vx), np.zeros_like(vv)
                if lex or d.lev.any():
                    start_p = xp.exp(xp.minimum(self.q, 700.))
                    if lex: skx[:] = xp.maximum(rx - self.rowsum(start_p * self.G), S0_DELTA * vx)
                    for r in np.flatnonzero(d.lev):
                        skv[r] = max(rv[r] - float(start_p @ self.D[r]), S0_DELTA * vv[r])
                    del start_p
                    if SLACK_HANDOFF: _slack_handoff(skx, skv, vx, vv, np.asarray(d.lev, bool), lex)
                fixed_x, fixed_v = xp.zeros_like(row_le), np.zeros_like(d.lev)
            else:
                skx, skv = self._sk
                fixed_x, fixed_v = self._slack_fixed
            free_x, free_v = row_le & ~fixed_x, d.lev & ~fixed_v

            def slack_log(centre, free):
                log_centre = np.full(centre.shape, -np.inf)
                with np.errstate(divide='ignore', invalid='ignore'):
                    log_centre[free] = np.log(centre[free])
                return log_centre

            log_x = xp.where(free_x, xp.log(skx), -xp.inf) if self.gpu else slack_log(skx, free_x)
            log_v = slack_log(skv, free_v)

            def recover_slack(u, gamma, log_centre, free):
                s = np.zeros_like(log_centre)
                with np.errstate(over='ignore', under='ignore', invalid='ignore'):
                    s[free] = np.exp(log_centre[free] - u[free] / gamma)
                return s

            def slack_x(u):
                if not lex: return xp.zeros_like(log_x)
                if self.gpu:
                    return xp.exp(xp.where(free_x, log_x - u / gamma_x, -xp.inf))
                return recover_slack(u, gamma_x, log_x, free_x)

            def slack_v(u):
                return recover_slack(u, gamma_free_v, log_v, free_v)

            def bad_slack(s, free, backend=np):
                return free & ((s < 1e-300) | ~backend.isfinite(s))

            gamma_free_v = gamma_v[free_v]
            sx, sv = slack_x(ux), slack_v(uv)
            bad_x, bad_v = bad_slack(sx, free_x, xp), bad_slack(sv, free_v)
            # Handle an invalid initial value as zero for this solve and
            # record it for repair. Overflowing trial points are rejected below.
            log_x[~xp.isfinite(sx)] = -np.inf
            log_v[~np.isfinite(sv)] = -np.inf
        Z, P, H, sp = self.plan4(base, ua, ub, ux, uv); f = phi(sp, ua, ub, ux, uv)
        # warm start: previous dual, extrapolated along the last dual move (accepted only if it lowers Phi_k)
        self.extrap = False
        if EXTRAP > 0 and getattr(self, 'prev_y', None) is not None:
            pA, pB, pX, pW = self.prev_y
            c_ = scaled(y0[0] + EXTRAP * (y0[0] - pA), y0[1] + EXTRAP * (y0[1] - pB),
                        y0[2] + EXTRAP * (y0[2] - pX) if hasG else y0[2], y0[3] + EXTRAP * (y0[3] - pW))
            cZ, cP, cH, csp = self.plan4(base, *c_); cf_ = phi(csp, *c_)
            if np.isfinite(cf_) and cf_ < f:
                ua, ub, ux, uv = c_; Z, P, H, sp, f = cZ, cP, cH, csp, cf_; self.extrap = True
            del cZ, cP, cH
        self.prev_y = y0
        # Shannon kernel: the warm start is first normalised by one exact row root and one exact column root
        ua = ua + xp.log(xp.maximum(self.rowsum(P), 1e-300) / ar); Z, P, H, sp = self.plan4(base, ua, ub, ux, uv)
        ub = ub + xp.log(xp.maximum(self.colsum(P), 1e-300) / br); Z, P, H, sp = self.plan4(base, ua, ub, ux, uv)
        f = phi(sp, ua, ub, ux, uv)
        newton = pcg = nls = 0; err = np.inf; self.sweeps = 0
        cf = not self.gpu and CPU_KERNELS
        gauge = [xp.ones(n) / np.sqrt(n)]
        if hasG and not lex and rw['X0']:
            V = rw['V'] - float(rw['V'].mean()); nv = float(xp.linalg.norm(V))
            if nv > 0: gauge.append(V / nv)
        def proj(v):
            for gv_ in gauge: v[:n] -= (v[:n] @ gv_) * gv_
            return v
        for it in range(NEWTON_MAX):
            t_ = _tick(xp)
            # (1) row-local elimination (alpha_i, and w_i of a row-wise row): safeguarded local Newton
            keep_ = (ua, ux, Z, P, H, sp)
            for _ in range(ROW_IT):
                if hasG:
                    # Shannon: exact alpha-only row root first (any scale), then the joint 2x2 local Newton
                    ua = ua + xp.log(xp.maximum(self.rowsum(P), 1e-300) / ar); Z, P, H, sp = self.plan4(base, ua, ub, ux, uv)
                    HG = H * self.G; hr, hg, hgg = self.rowsum(H), self.rowsum(HG), self.rowsum(HG * self.G); del HG
                    ga_ = ar - self.rowsum(P); gx_ = rx - self.rowsum(P * self.G)
                    if SLACK:
                        ax_ = xp.ones(m, bool)
                        if lex:
                            sx = slack_x(ux); gx_ -= sx; hgg += sx / gamma_x
                    else:
                        ax_ = xp.ones(m, bool) if not lex else ((ux > 0) | (gx_ < 0))
                    i11, i12, i22, gxa_, _ = self.local_block(hr, hg, hgg, gx_, ax_, Gmax)
                    ua = ua + xp.clip(-(i11 * ga_ + i12 * gxa_), -ZCAP, ZCAP)
                    if SLACK:
                        ux = ux + xp.clip(-(i12 * ga_ + i22 * gxa_), -ZCAP, ZCAP)
                    else:
                        ux = ux + xp.where(ax_, xp.clip(-(i12 * ga_ + i22 * gxa_), -ZCAP, ZCAP), 0.)
                        if lex: ux = xp.maximum(ux, 0.)
                else:
                    ua = ua + xp.clip(xp.log(xp.maximum(self.rowsum(P), 1e-300) / ar), -ZCAP, ZCAP)   # exact row root (Shannon)
                Z, P, H, sp = self.plan4(base, ua, ub, ux, uv)
            f_ = phi(sp, ua, ub, ux, uv)
            if np.isfinite(f_) and f_ <= f: f = f_
            else: ua, ux, Z, P, H, sp = keep_          # the local Newton step raised Phi_k: skip it
            del keep_
            # (2) gradient and Hessian sums
            if cf:
                row = np.empty(m); col = np.zeros(n); rowG = np.empty(m); rowGG = np.empty(m)
                RD0p = np.empty((max(R, 1), m)); RGp = np.empty((max(R, 1), m)); sd2p = np.zeros(max(R, 1))
                _kern(xp)['stat'](None, None, (np.int32(m), np.int32(R), np.int32(hasG), self.rptr, self.Fj, P, self.G,
                                               self.D, d.a, float(KEEP), row, col, rowG, rowGG, RD0p, RGp, sd2p))
                hrow = np.empty(m); hcol = np.zeros(n); hrowG = np.empty(m); hrowGG = np.empty(m)
                RD0 = np.empty((max(R, 1), m)); RG = np.empty((max(R, 1), m)); sd2 = np.zeros(max(R, 1))
                _kern(xp)['stat'](None, None, (np.int32(m), np.int32(R), np.int32(hasG), self.rptr, self.Fj, H, self.G,
                                               self.D, d.a, float(KEEP), hrow, hcol, hrowG, hrowGG, RD0, RG, sd2))
                if hasG: gx = rx - rowG
                side = RD0p[:R].sum(1) if R else np.zeros(0)
            else:
                row = self.rowsum(P); col = self.colsum(P); hrow = self.rowsum(H); hcol = self.colsum(H)
                if hasG:
                    rowG = self.rowsum(P * self.G); gx = rx - rowG
                    HG = H * self.G; hrowG = self.rowsum(HG); hrowGG = self.rowsum(HG * self.G); del HG
                side = np.array([float(xp.sum(P * self.D[r])) for r in range(R)]) if R else np.zeros(0)
            ga = ar - row; gb = br - col; gv = rv - side
            if SLACK:
                sx, sv = slack_x(ux), slack_v(uv)
                bad_x |= bad_slack(sx, free_x, xp); bad_v |= bad_slack(sv, free_v)
                if lex:
                    gx -= sx
                    hrowGG += sx / gamma_x
                gv -= sv
                hslack_v = sv / gamma_v
                prx, prv = gx if hasG else None, gv if R else None
            else:
                prx = (ux - xp.maximum(ux - gx, 0) if lex else gx) if hasG else None
                prv = np.where(d.lev, uv - np.maximum(uv - gv, 0), gv) if R else None
            err = float(xp.linalg.norm(xp.concatenate((ga, gb)))) / d.abnorm
            if hasG: err = max(err, float(xp.linalg.norm(prx)) / (1 + float(xp.linalg.norm(d.rw['rhs']))))
            if R: err = max(err, float(np.linalg.norm(prv)) / (1 + float(np.linalg.norm(d.rv))))
            if err <= tol: break
            # (3) Newton step on (beta, scalar w): Schur complement after the row-local blocks
            if SLACK:
                actx = xp.ones(m, bool) if hasG else None
                actv = np.ones(R, bool)
            else:
                actx = (xp.ones(m, bool) if not lex else ((ux > 0) | (gx < 0))) if hasG else None
                actv = (~d.lev) | (uv > 0) | (gv < 0)
            i11, i12, i22, gxa, Ge = self.local_block(hrow, hrowG if hasG else None, hrowGG if hasG else None,
                                                      gx if hasG else None, actx, Gmax)
            def Linv(r0, r1): return i11 * r0 + i12 * r1, i12 * r0 + i22 * r1
            if SLACK:
                actvf = xp.ones(R) if R else xp.zeros(1)
                hslack_schur = xp.asarray(hslack_v) if self.gpu and R else hslack_v
            else:
                actvf = xp.asarray(actv.astype(float)) if R else xp.zeros(1)
            tb = xp.empty(self.nF)
            def Sx(y):
                yb = y[:n]; yv = y[n:] * actvf if R else xp.zeros(1)
                if cf:
                    o = np.zeros(n + R)
                    _kern(xp)['sx'](None, None, (np.int32(m), np.int32(R), np.int32(hasG), self.rptr, self.Fj, H, self.D,
                                                 Ge if hasG else self.G, i11, i12, i22, np.ascontiguousarray(yb), yv, o[:n], o[n:]))
                    if SLACK:
                        if R: o[n:] += hslack_v * yv
                    elif R: o[n:] *= actvf
                    return o
                if self.fused:
                    K = _kern(xp); bl = (self.nF + 255) // 256
                    K['tcomp']((bl,), (256,), (np.int64(self.nF), np.int32(R), self.Fj, H, self.D, yb, yv, tb))
                else:
                    tb[:] = H * (yb[self.Fj] + (yv @ self.D if R else 0.))
                r0 = self.rowsum(tb); r1 = self.rowsum(tb * Ge) if hasG else xp.zeros(m)
                z0, z1 = Linv(r0, r1)
                if self.fused:
                    _kern(xp)['t2comp'](((self.nF + 255) // 256,), (256,), (np.int64(self.nF), np.int32(hasG), self.Fi, H,
                                                                           Ge if hasG else self.G, z0, z1, tb))
                else:
                    tb[:] = tb - H * (z0[self.Fi] + (z1[self.Fi] * Ge if hasG else 0.))
                o = xp.empty(n + R); o[:n] = self.colsum(tb)
                if SLACK:
                    if R: o[n:] = self.D @ tb + hslack_schur * yv
                elif R: o[n:] = (self.D @ tb) * actvf
                return o
            z0, z1 = Linv(ga, gxa)
            if self.fused:
                t2 = tb; _kern(xp)['lmap'](((self.nF + 255) // 256,), (256,), (np.int64(self.nF), np.int32(hasG), self.Fi, H,
                                                                             Ge if hasG else self.G, z0, z1, t2))
            else:
                t2 = H * (z0[self.Fi] + (z1[self.Fi] * Ge if hasG else 0.))
            rb = -gb + self.colsum(t2)
            rvv = (-xp.asarray(gv) + self.D @ t2) * actvf if R else xp.zeros(0)
            rhs = proj(xp.concatenate((rb, rvv)))
            # Jacobi preconditioner: diag of the Schur matrix (one pass)
            if cf:
                oc = np.zeros(n); _kern(xp)['quadcol'](None, None, (np.int32(m), np.int32(hasG), self.rptr, self.Fj, H,
                                                                   Ge if hasG else self.G, i11, i12, i22, oc))
                db_ = hcol - oc
            elif self.fused:
                _kern(xp)['quadk'](((self.nF + 255) // 256,), (256,), (np.int64(self.nF), np.int32(hasG), self.Fi, H,
                                                                     Ge if hasG else self.G, i11, i12, i22, tb))
                db_ = hcol - self.colsum(tb)
            else:
                e0, e1 = i11[self.Fi], i12[self.Fi]
                quad = H * H * (e0 + 2 * e1 * Ge + i22[self.Fi] * Ge * Ge) if hasG else H * H * e0
                db_ = hcol - self.colsum(quad); del quad
            if R and cf:
                RD0 = RD0[:R]; RD1 = RG[:R] * actx[None, :] if hasG else np.zeros((R, m))
                dv_ = sd2[:R] - np.stack([np.sum(i11 * RD0[r] ** 2 + 2 * i12 * RD0[r] * RD1[r] + i22 * RD1[r] ** 2) for r in range(R)])
                if SLACK:
                    dv_ += hslack_v
                else:
                    dv_ = np.where(actvf > 0, dv_, 1.)
            elif R:
                RD0 = xp.stack([self.rowsum(H * self.D[r]) for r in range(R)])
                RD1 = xp.stack([self.rowsum(H * Ge * self.D[r]) for r in range(R)]) if hasG else xp.zeros((R, m))
                dv_ = xp.stack([xp.sum(H * self.D[r] ** 2) for r in range(R)]) - \
                      xp.stack([xp.sum(i11 * RD0[r] ** 2 + 2 * i12 * RD0[r] * RD1[r] + i22 * RD1[r] ** 2) for r in range(R)])
                if SLACK:
                    dv_ += hslack_schur
                else:
                    dv_ = xp.where(actvf > 0, dv_, 1.)
            # tiny ridge: a column whose free entries are all saturated has ~zero curvature
            diag = xp.concatenate((xp.maximum(db_, RIDGE_J * hcol + 1e-300) + RIDGE_J * d.b,
                                   xp.maximum(dv_, 1e-300) if R else xp.zeros(0)))
            Minv = 1. / diag
            _acc('setup', t_, xp); t_ = _tick(xp)
            def build_pre():
                # factor of the active-entry Schur matrix (entries with H >= KEEP a_i): sparse LU when the active support is
                # sparse (<= 2 (m + n) entries), dense Cholesky otherwise; scalar rows bordered exactly
                act_e = H >= KEEP * d.a[self.Fi]; nact = int(act_e.sum()); Mlu = None
                cnt = self.rowsum(act_e.astype(float)); nnzS = float(cnt @ cnt) + n; del cnt
                sparse_F = nnzS <= SCHUR_SPARSE * n * n          # one rule: sparse Schur matrix -> sparse LU, else dense Cholesky
                if sparse_F:
                    if self.direct_beta(H, act_e, hcol, i11, i12, i22, Ge, rhs[:n], gauge, check=False) is not None: Mlu = self.lu_pre
                    kind = 'lu'
                if Mlu is None and n <= DENSE_N and (not sparse_F or (SLACK and self.gpu)):
                    Mlu = self.dense_pc(H, hcol, i11, i12, i22, Ge, gauge); kind = 'chol'
                del act_e
                if Mlu is None: return None
                arow = [r for r in range(R) if actv[r]] if R else []
                if not arow:
                    return (lambda r_: proj(xp.concatenate((Mlu(r_[:n]), xp.zeros(R))))) if R else (lambda r_: proj(Mlu(r_))), kind
                Zl = []; Sbw = []
                for r in arow:
                    z0_, z1_ = Linv(RD0[r], RD1[r]); Zl.append((z0_, z1_))
                    Sbw.append(self.colsum(H * self.D[r]) - self.colsum(H * (z0_[self.Fi] + (z1_[self.Fi] * Ge if hasG else 0.))))
                Sww = np.array([[float(xp.sum(H * self.D[r] * self.D[q_])) - float(Zl[a_][0] @ RD0[q_] + Zl[a_][1] @ RD1[q_])
                                 for q_ in arow] for a_, r in enumerate(arow)]).reshape(len(arow), len(arow))
                if SLACK:
                    k_ = np.arange(len(arow)); Sww[k_, k_] += hslack_v[arow]
                X = [Mlu(v) for v in Sbw]
                Sc = Sww - np.array([[float(Sbw[a_] @ X[b_]) for b_ in range(len(arow))] for a_ in range(len(arow))])
                Sc = Sc + 1e-14 * max(np.abs(np.diag(Sc)).max(), 1e-300) * np.eye(len(arow))
                if SLACK and self.gpu:
                    # Every dense coordinate is active. Keep the bordered application on the device.
                    try: border_inv = np.linalg.solve(Sc, np.eye(R))
                    except np.linalg.LinAlgError: border_inv = np.zeros_like(Sc)
                    border_inv = xp.asarray(border_inv)
                    Sbw_dev, X_dev = xp.stack(Sbw), xp.stack(X)
                    def Mb_device(r_):
                        yb_ = Mlu(r_[:n])
                        yv_ = border_inv @ (r_[n:] - Sbw_dev @ yb_)
                        return proj(xp.concatenate((yb_ - yv_ @ X_dev, yv_)))
                    return Mb_device, kind
                def Mb(r_):
                    yb_ = Mlu(r_[:n]); yv = np.zeros(R)
                    rv_ = np.array([float(_h(r_[n + r])) for r in arow]) - np.array([float(v @ yb_) for v in Sbw])
                    try: yv_ = np.linalg.solve(Sc, rv_)
                    except np.linalg.LinAlgError: yv_ = np.zeros(len(arow))
                    for a_, r in enumerate(arow): yv[r] = yv_[a_]; yb_ = yb_ - yv_[a_] * X[a_]
                    return proj(xp.concatenate((yb_, xp.asarray(yv))))
                return Mb, kind
            # PCG on the Schur system: Jacobi preconditioner; Eisenstat-Walker forcing term floored at the outer target.
            # Only when Jacobi-PCG reaches PCG_MAX is the Schur matrix factored and used as the preconditioner (kept while
            # the preconditioned PCG needs <= PRE_REFRESH iterations; dropped when F changes)
            nr = float(xp.linalg.norm(rhs))
            tolr = max(min(0.1, np.sqrt(nr)) * nr, CG_FLOOR * tol * d.abnorm)
            if getattr(self, 'pre_nF', None) != self.nF: self.pre = None
            def pcg_run(M, cap):
                y = xp.zeros(n + R); r = rhs.copy(); z = M(r); pdir = z.copy(); rz = r @ z; y_ok = y.copy(); k = -1; ok = False
                for k in range(cap):
                    Ap = proj(Sx(pdir)); al = rz / xp.maximum(pdir @ Ap, 1e-300); y += al * pdir; r -= al * Ap
                    rr_ = float(r @ r)
                    if not np.isfinite(rr_): y = y_ok; break
                    if rr_ <= tolr * tolr: ok = True; break
                    if (k + 1) % 10 == 0: y_ok = y.copy()
                    z = M(r); rz2 = r @ z; pdir = z + (rz2 / rz) * pdir; rz = rz2
                if not bool(xp.isfinite(y).all()): y = y_ok
                return proj(y), k + 1, ok
            y = None
            if self.pre is not None:
                y, k1, ok = pcg_run(self.pre[0], PCG_MAX); pcg += k1; self.npre_its = getattr(self, 'npre_its', 0) + k1
                if k1 > PRE_REFRESH or not ok: self.pre = None
                if not ok: y = None
            if y is None and getattr(self, 'use_fact', False):
                # Jacobi-PCG has failed before in this run: factor directly
                t_f = _tick(xp); bp = build_pre(); _acc('factor', t_f, xp)
                if bp is not None:
                    self.pre = bp; self.pre_nF = self.nF; self.nfact = getattr(self, 'nfact', 0) + 1
                    y, k1, ok = pcg_run(bp[0], PCG_MAX); pcg += k1
            if y is None:
                y, k1, ok = pcg_run(lambda r_: Minv * r_, PCG_MAX); pcg += k1
                self.jfail = 0 if ok else getattr(self, 'jfail', 0) + 1   # consecutive Jacobi-PCG failures
                if not ok and PRECOND_ON_FAIL and self.jfail >= 2:
                    self.use_fact = True
                    t_f = _tick(xp); bp = build_pre(); _acc('factor', t_f, xp)
                    if bp is not None:
                        self.pre = bp; self.pre_nF = self.nF; self.nfact = getattr(self, 'nfact', 0) + 1
                        y2, k2, ok2 = pcg_run(bp[0], PCG_MAX); pcg += k2
                        if ok2 or float(xp.linalg.norm(rhs - proj(Sx(y2)))) < float(xp.linalg.norm(rhs - proj(Sx(y)))): y = y2
            k = k1 - 1
            _acc('pcg', t_, xp); t_ = _tick(xp)
            dyb, dyv = y[:n], (y[n:] * actvf if R else xp.zeros(0))
            if cf: _kern(xp)['tcomp'](None, None, (np.int64(self.nF), np.int32(R), self.Fj, H, self.D, np.ascontiguousarray(dyb),
                                                  np.ascontiguousarray(dyv) if R else np.zeros(1), tb))
            elif self.fused: _kern(xp)['tcomp'](((self.nF + 255) // 256,), (256,), (np.int64(self.nF), np.int32(R), self.Fj, H, self.D,
                                                                                    dyb, xp.asarray(dyv if R else np.zeros(1)), tb))
            else: tb[:] = H * (dyb[self.Fj] + (dyv @ self.D if R else 0.))
            b0 = self.rowsum(tb); b1 = self.rowsum(tb * Ge) if hasG else xp.zeros(m)
            dua, dux = Linv(-ga - b0, -gxa - b1)
            if SLACK:
                dub, duv = dyb, _h(dyv)
            else:
                dub = dyb; duv = np.where(actv, _h(dyv), 0.) if R else np.zeros(0)
                if hasG: dux = xp.where(actx, dux, 0.)
            # a single dual coordinate never moves by more than the logit range ZCAP (columns or rows whose free
            # entries are all saturated have ~zero curvature); kept only while it is still a descent direction
            slope = float(ga @ dua) + float(gb @ dub) + (float(gx @ dux) if hasG else 0.) + (float(gv @ duv) if R else 0.)
            if COORD_CLIP:
                cua, cub = xp.clip(dua, -ZCAP, ZCAP), xp.clip(dub, -ZCAP, ZCAP)
                cux = xp.clip(dux, -ZCAP / Gmax, ZCAP / Gmax) if hasG else dux       # w_i of a row-wise row moves z by w_i G
                cuv = np.clip(duv, -ZCAP / Dmx, ZCAP / Dmx) if R else duv              # scalar w_r moves z by w_r D_r
                cs_ = float(ga @ cua) + float(gb @ cub) + (float(gx @ cux) if hasG else 0.) + (float(gv @ cuv) if R else 0.)
                if cs_ < 0: dua, dub, dux, duv, slope = cua, cub, cux, cuv, cs_
            if not np.isfinite(slope) or slope >= 0: break
            # Armijo backtracking; the first trial keeps every logit change within the logit range ZCAP
            step = 1.
            if LS_CAP:
                if self.fused:
                    o = xp.zeros(1); _kern(xp)['dz'](((self.nF + 255) // 256,), (256,), (np.int64(self.nF), np.int32(R), np.int32(hasG),
                        self.Fi, self.Fj, dua, dub, dux if hasG else xp.zeros(1), xp.asarray(duv if R else np.zeros(1)), self.G, self.D, o))
                    dzm = float(o[0])
                else:
                    zz = dua[self.Fi] + dub[self.Fj] + (dux[self.Fi] * self.G if hasG else 0.) + (duv @ self.D if R else 0.)
                    dzm = float(np.max(np.abs(zz)))
                dzm = max(dzm, float(xp.abs(dua).max()), float(xp.abs(dub).max()))   # dual coordinates within ZCAP as well
                if not np.isfinite(dzm): break
                if dzm > ZCAP: step = ZCAP / dzm
            for ls in range(60):
                nua, nub = ua + step * dua, ub + step * dub
                nux = ux + step * dux if hasG else ux
                if not SLACK and hasG and lex: nux = xp.maximum(nux, 0.)
                nuv = uv + step * duv if R else uv
                if not SLACK and R: nuv = np.where(d.lev, np.maximum(nuv, 0), nuv)
                nZ, nP, nH, nsp = self.plan4(base, nua, nub, nux, nuv); nf = phi(nsp, nua, nub, nux, nuv); nls += 1
                if SLACK:
                    if np.isfinite(nf) and nf <= f + 1e-4 * slope * step + 1e-15 * abs(f): break
                elif nf <= f + 1e-4 * slope * step + 1e-15 * abs(f): break
                step *= .5
            else:
                if SLACK:
                    _acc('line_search', t_, xp)
                    break
            _acc('line_search', t_, xp)
            if SLACK:
                sp = nsp
            ua, ub, ux, uv, Z, P, H, f = nua, nub, nux, nuv, nZ, nP, nH, nf; newton += 1
            # exact gauge recentring (z unchanged)
            t = float(ub.mean()); ub = ub - t; ua = ua + t
            if len(gauge) > 1:
                Vc = rw['V']; t = float(Vc @ ub) / float(Vc @ Vc); ub = ub - t * Vc; ux = ux + t
        self.q = xp.log(xp.maximum(P, 1e-300))
        self.A, self.B, self.XR, self.W = rho * ua, rho * ub, rho * ux, rho * uv
        if SLACK:
            def update_slack(s, old_s, multiplier, scale, fixed, free, bad, backend=np):
                bad |= bad_slack(s, free, backend)
                if not SLACK_FIX:
                    # Keep a positive centre in the no-fix arm.
                    s[bad] = backend.maximum(backend.where(backend.isfinite(s[bad]), s[bad], old_s[bad]), 1e-300)
                    return s, fixed, 0, 0
                release = fixed & (multiplier < 0.)
                fix = free & (bad | ((multiplier > self.tau) & (s < DELTA_SLACK * scale)))
                fixed = (fixed & ~release) | fix
                s[fixed] = 0.
                s[release] = S0_DELTA * scale[release]
                return s, fixed, int(release.sum()), int((bad & fix).sum())

            sx, fixed_x, released_x, repaired_x = update_slack(
                slack_x(ux), skx, self.XR if hasG else ux[:0], vx, fixed_x, free_x, bad_x, xp)
            sv, fixed_v, released_v, repaired_v = update_slack(
                slack_v(uv), skv, self.W, vv, fixed_v, free_v, bad_v)
            self._sk, self._slack_fixed = (sx, sv), (fixed_x, fixed_v)
            self.slack_fixed = int(fixed_x.sum()) + int(fixed_v.sum())
            self.slack_released = getattr(self, 'slack_released', 0) + released_x + released_v
            self.slack_repairs = getattr(self, 'slack_repairs', 0) + repaired_x + repaired_v
            if released_x or released_v or (fixed_x & free_x).any() or (fixed_v & free_v).any():
                self.pre = None
        self.it += 1; self.newton = newton; self.pcg = pcg; self.nls = nls; self.inner_err = err


    def local_block(self, row, rowG, rowGG, gx, actx, Gmax):
        """Row-local elimination hook (also used with row-wise inequality constraints). The local unknowns of row i are
        (ua_i, ux_i) with L_i = [[row, rowG], [rowG, rowGG]] built from ALL entries of the row in F; returns the
        inverse entries (i11, i12, i22), the local gradient part gxa of ux, and Ge = G on active ux rows (None: no G)."""
        xp = self.xp; m = self.m
        if rowG is None:
            return 1. / (row + 1e-300), xp.zeros(m), xp.zeros(m), xp.zeros(m), None
        # ridge relative to the row mass: a row whose mass sits only on G = 0 entries has no xr curvature
        l11 = row * (1 + RIDGE) + 1e-300; l12 = xp.where(actx, rowG, 0.)
        l22 = xp.where(actx, rowGG + 1e-10 * row * Gmax * Gmax + 1e-300, 1.)
        det = l11 * l22 - l12 * l12
        return l22 / det, -l12 / det, l11 / det, xp.where(actx, gx, 0.), self.G * actx[self.Fi]

    def dense_pc(self, P, col, i11, i12, i22, Ge, gauge):
        """Dense Cholesky of S~ = diag(col) - Y^T Y + gamma U U^T. Y holds the row-local factor rows over the active
        entries (P >= DPC_KEEP a_i): row i gives r1 = sqrt(i11) P + i12/sqrt(i11) P G and r2 = sqrt(i22 - i12^2/i11) P G,
        so Y^T Y is the exact row-local coupling on those entries; U are the gauge directions. Returns r -> S~^-1 r."""
        xp = self.xp; m, n = self.m, self.n; d = self.d
        if self.gpu:
            import cupyx.scipy.sparse as sp_
        else:
            import scipy.sparse as sp_
        act = P >= DPC_KEEP * d.a[self.Fi]; ea = xp.nonzero(act)[0]; ia = self.Fi[ea]; ja = self.Fj[ea]; pa = P[ea]
        s11 = xp.sqrt(xp.maximum(i11, 1e-300))
        v1 = s11[ia] * pa; rows = [ia]; cols = [ja]; vals = [v1]
        if Ge is not None:
            ga = Ge[ea]; v1 += (i12 / s11)[ia] * pa * ga
            s22 = xp.sqrt(xp.maximum(i22 - i12 * i12 / xp.maximum(i11, 1e-300), 0.))
            rows.append(ia + m); cols.append(ja); vals.append(s22[ia] * pa * ga)
        cnt = xp.bincount(ia, minlength=m).astype(float); T = float(cnt @ cnt) * len(vals)
        ft = xp.float32 if DPC_FP32 else xp.float64     # dense branch only; SpGEMM stays FP64
        if T > DPC_DENSE_T:
            Y = xp.zeros((len(vals) * m, n), dtype=ft)
            for k_, (r_, v_) in enumerate(zip(rows, vals)): Y[r_, ja] = v_.astype(ft)
            if self.gpu: S = -(Y.T @ Y)
            else:
                from scipy.linalg.blas import dsyrk, ssyrk
                S = -(ssyrk if DPC_FP32 else dsyrk)(1., Y.T, trans=0, lower=1); S = S + xp.tril(S, -1).T
            del Y
        else:
            Y = sp_.coo_matrix((xp.concatenate(vals), (xp.concatenate(rows), xp.concatenate(cols))), shape=(2 * m, n)).tocsr()
            S = -(Y.T @ Y).toarray(); del Y
        dg = xp.arange(n); S[dg, dg] += col.astype(S.dtype)
        gam = float(col.mean())
        for u in gauge: S += (gam * xp.outer(u, u)).astype(S.dtype)
        dmax = float(xp.abs(S[dg, dg]).max())
        for sh in ((1e-6, 1e-5, 1e-4) if S.dtype == xp.float32 else (1e-12, 1e-9, 1e-6)):
            Sk = S.copy(); Sk[dg, dg] += sh * dmax
            try:
                if self.gpu:
                    import cupyx.scipy.linalg as cl
                    Lc = xp.linalg.cholesky(Sk)
                    if not bool(xp.isfinite(Lc).all()): raise ValueError
                    def Mc(r, Lc=Lc): return cl.solve_triangular(Lc, cl.solve_triangular(Lc, r.astype(Lc.dtype), lower=True), lower=True, trans='T').astype(xp.float64)
                else:
                    import scipy.linalg as sl
                    cf = sl.cho_factor(Sk, lower=True, check_finite=False)
                    def Mc(r, cf=cf): return sl.cho_solve(cf, r.astype(cf[0].dtype), check_finite=False).astype(np.float64)
                return Mc
            except Exception:
                continue
        return None

    def direct_beta(self, P, act_e, col, i11, i12, i22, Ge, rb, gauge, check=False):
        """S_bb = diag(col) - sum_i U_i L_i^{-1} U_i^T over the active entries of row i (U rows P_e [1, G_e]);
        the gauge null directions are removed by pinning one coordinate per direction, then the solution
        is projected back. Sparse QR (cusolver) on the device, SuperLU on the host."""
        xp = self.xp; m, n = self.m, self.n
        ea = xp.nonzero(act_e)[0]; ia = self.Fi[ea]; ja = self.Fj[ea]; pa = P[ea]; ga = Ge[ea] if Ge is not None else None
        cnt = xp.searchsorted(ia, xp.arange(m + 1, dtype=ia.dtype)); start = cnt[:-1]; cnt = (cnt[1:] - cnt[:-1]).astype(xp.int64)
        start = start.astype(xp.int64)
        pairs = cnt * cnt; off = xp.concatenate((xp.zeros(1, pairs.dtype), xp.cumsum(pairs))); T = int(off[-1])
        idx = xp.arange(T); rr = xp.searchsorted(off, idx, side='right') - 1; loc = idx - off[rr]; k = cnt[rr]
        e1 = start[rr] + loc // k; e2 = start[rr] + loc % k
        if ga is not None:
            val = pa[e1] * pa[e2] * (i11[rr] + i12[rr] * (ga[e1] + ga[e2]) + i22[rr] * ga[e1] * ga[e2])
        else:
            val = pa[e1] * pa[e2] * i11[rr]
        rows_ = xp.concatenate((ja[e1], xp.arange(n, dtype=ja.dtype))); cols_ = xp.concatenate((ja[e2], xp.arange(n, dtype=ja.dtype)))
        vals = xp.concatenate((-val, col * (1 + max(RIDGE, DIRECT_RIDGE)) + 1e-300))
        # pin: one coordinate per gauge direction (largest |entry| among the unpinned)
        # pins must make the gauge block nonsingular: [u_k(pin_l)] invertible. Greedy: each new pin maximises
        # the residual of the next gauge vector after removing its fit on the previous pins.
        pins = []; U = np.stack([_h(u) for u in gauge], 1)      # (n, k), host (k <= 2)
        for k_ in range(U.shape[1]):
            if pins:
                coef = np.linalg.lstsq(U[pins][:, :k_], U[pins][:, k_], rcond=None)[0]
                resid = U[:, k_] - U[:, :k_] @ coef
            else: resid = U[:, k_]
            score = np.abs(resid).copy()
            for p_ in pins: score[p_] = -1.
            pins.append(int(np.argmax(score)))
        if self.gpu and DIRECT_DEVICE:
            import cupyx.scipy.sparse as csp
            import cupyx.scipy.sparse.linalg as cspl
            Smat = csp.coo_matrix((vals, (rows_, cols_)), shape=(n, n)).tocsr()
            keep = xp.ones(n, bool); keep[pins] = False; kidx = xp.nonzero(keep)[0]
            Sk = Smat[kidx][:, kidx]; sol = xp.zeros(n); sol[kidx] = cspl.spsolve(Sk, rb[kidx])
        else:
            # host SuperLU on the (small) Schur matrix; vectors move once each way
            import scipy.sparse as sp, scipy.sparse.linalg as spl
            Smat = sp.coo_matrix((_h(vals), (_h(rows_), _h(cols_))), shape=(n, n)).tocsr()
            keep = np.ones(n, bool); keep[pins] = False; kidx = np.nonzero(keep)[0]
            Sk = Smat[kidx][:, kidx].tocsc()
            if check and self.bw_ok is None:
                from scipy.sparse.csgraph import reverse_cuthill_mckee
                o = reverse_cuthill_mckee(Sk.tocsr(), symmetric_mode=True); Sc_ = Sk.tocsr()[o][:, o].tocoo()
                bw = int(np.abs(Sc_.row - Sc_.col).max()) if Sc_.nnz else 0; self.bw_ok = bw <= BW_FRAC * n
            if check and not self.bw_ok: return None
            try:
                lu = spl.splu(Sk, permc_spec='MMD_AT_PLUS_A', options=dict(SymmetricMode=True), diag_pivot_thresh=0.)
            except RuntimeError:            # exactly singular factor: this Newton step falls back to PCG
                self.lu_pre = None; return None
            if lu.L.nnz + lu.U.nnz > LU_FILL_MAX * Sk.nnz: self.no_direct = True   # fill too large: PCG from now on
            def Mlu(r_, lu=lu, kidx=kidx):
                o = np.zeros(n); o[kidx] = lu.solve(_h(r_)[kidx]); return xp.asarray(o)
            self.lu_pre = Mlu; sol = Mlu(rb)
            if not bool(xp.isfinite(sol).all()): self.lu_pre = None; return None     # failed solve: PCG instead
        return sol

    # ---- certificate ----------------------------------------------------------------------------
    def stats(self, dense=False):
        xp = self.xp; d = self.d; cm = d.cmax; m, n, R = self.m, self.n, d.R
        P = xp.exp(xp.minimum(self.q, 700.))
        row = self.rowsum(P); col = self.colsum(P)
        em = float(xp.linalg.norm(xp.concatenate((row - d.a, col - d.b)))) / d.abnorm
        side2 = rhs2 = sign2 = comp2 = 0.; dobj = -cm * float(d.a @ self.A + d.b @ self.B)
        if self.hasG:
            rw = d.rw; val = self.rowsum(P * self.G); res = val - rw['rhs']
            viol = xp.maximum(res, 0) if rw['le'] else res; side2 += float(viol @ viol); rhs2 += float(rw['rhs'] @ rw['rhs'])
            xro = cm * self.XR; dobj -= float(rw['rhs'] @ xro)
            if rw['le']: sign2 += float(xp.sum(xp.minimum(xro, 0) ** 2)); comp2 += float(xp.sum((xro * res) ** 2))
        if R:
            val = np.array([float(xp.sum(P * self.D[r])) for r in range(R)]); res = val - d.rv
            viol = np.where(d.lev, np.maximum(res, 0), res); side2 += float(viol @ viol); rhs2 += float(d.rv @ d.rv)
            Wo = cm * self.W; dobj -= float(d.rv @ Wo)
            sign2 += float(np.sum(np.where(d.lev, np.minimum(Wo, 0), 0) ** 2)); comp2 += float(np.sum(np.where(d.lev, Wo * res, 0) ** 2))
        es = np.sqrt(side2) / (1 + np.sqrt(rhs2)); po = cm * float(xp.sum(self.c * P))
        if dense and not self.gpu and CPU_KERNELS:
            neg2 = d.price_cpu(self.A, self.B, self.XR, self.W, self.rptr, self.Fj, -np.inf)[3] * cm * cm
        elif dense:
            neg2 = 0.
            for s in range(0, m, 512):
                e = min(m, s + 512); Sb = d.S(s, e, self.A, self.B, self.XR, self.W); neg2 += float(xp.sum(xp.minimum(Sb, 0) ** 2))
            neg2 *= cm * cm
        else:
            S = self.sfree(self.A, self.B, self.XR, self.W)
            neg2 = float(xp.sum(xp.minimum(S, 0) ** 2)) * cm * cm
        ed = max(np.sqrt(neg2), np.sqrt(sign2)) / (1 + d.cost_norm)
        eg = abs(po - dobj) / (1 + abs(po) + abs(dobj)); ep = max(em, es)
        return dict(pobj=po, dobj=dobj, eta_p=ep, eta_d=ed, eta_g=eg, eta_max=max(ep, ed, eg))

    def repair(self, shrink=False, price=True):
        """Dense pricing: entries off F with S < -REPAIR rejoin F at log(a_i b_j) + NEW_LOG; with shrink, F entries
        with S > SHRINK and P < 1e-14 a_i leave F (they rejoin by pricing). Returns (added, dropped, min S of added)."""
        xp = self.xp; d = self.d; add = []; smin = 0.
        if not price: add = [xp.zeros(0, xp.int64)]; rng = (); inF = None      # F-only step (shrink), no dense pass
        elif not self.gpu and CPU_KERNELS:
            add, vals, smin, _ = d.price_cpu(self.A, self.B, self.XR, self.W, self.rptr, self.Fj, -REPAIR); inF = None
            if PRICE_ROW and add.size:
                # keys are row-major: rank the entries of each row by S and keep the PRICE_ROW smallest
                o = np.lexsort((vals, add // self.n)); add = add[o]; r_ = add // self.n
                start = np.searchsorted(r_, r_, side='left'); add = np.sort(add[np.arange(add.size) - start < PRICE_ROW])
            add = [add]; rng = ()
        else:
            inF = xp.zeros((self.m, self.n), dtype=bool); inF[self.Fi, self.Fj] = True; rng = range(0, self.m, 512)
        for s in rng:
            e = min(self.m, s + 512); Sb = d.S(s, e, self.A, self.B, self.XR, self.W)
            cand = (Sb < -REPAIR) & ~inF[s:e]
            if PRICE_ROW and PRICE_ROW < self.n and bool(cand.any()):
                Sm = xp.where(cand, Sb, xp.inf); smin = min(smin, float(Sm.min()))
                idx = xp.argpartition(Sm, PRICE_ROW - 1, axis=1)[:, :PRICE_ROW]; rr = xp.arange(e - s)[:, None].repeat(PRICE_ROW, 1)
                ok = xp.isfinite(Sm[rr, idx]); add.append((rr[ok] + s).astype(xp.int64) * self.n + idx[ok]); del Sm
                del Sb; continue
            i, j = xp.nonzero(cand); add.append((i + s).astype(xp.int64) * self.n + j)
            if i.size: smin = min(smin, float(Sb[i, j].min()))
            del Sb
        del inF
        add = xp.concatenate(add); q = self.q; dropped = 0
        if shrink:
            Sf = self.sfree(self.A, self.B, self.XR, self.W)
            live = ~((Sf > SHRINK) & (q < xp.log(1e-14 * d.a[self.Fi]))); del Sf
            dropped = self.nF - int(live.sum())
        else: live = None
        if dropped and not add.size:
            self.subset(live)
        elif add.size and SCREEN_FAST and not self.gpu and (d.R == 0 or self.D.ndim == 2):
            if dropped: self.subset(live)
            self._insert(add, xp.log(d.a[add // self.n] * d.b[add % self.n]) + NEW_LOG)
        elif add.size or dropped:
            keys = self.keys if live is None else self.keys[live]
            if live is not None: q = q[live]
            # release the per-entry arrays before the new F is built (memory peak at large F)
            self.c = self.D = self.G = self.Fi = self.Fj = self.perm = self.q = None; del live
            if self.gpu: xp.get_default_memory_pool().free_all_blocks()
            keys = xp.concatenate((keys, add)); q = xp.concatenate((q, xp.log(d.a[add // self.n] * d.b[add % self.n]) + NEW_LOG))
            order = xp.argsort(keys); self.set_keys(keys[order], q[order])
            if self.gpu: xp.get_default_memory_pool().free_all_blocks()
        return int(add.size), dropped, smin

    def point(self):
        xp = self.xp; d = self.d; cm = d.cmax
        P = xp.zeros((self.m, self.n)); P.ravel()[self.keys] = xp.exp(xp.minimum(self.q, 700.))
        w = [None] * len(d.layout)
        for kind, idx in d.layout:
            if kind == 'rw': w[d.rw['owner']] = self.XR * cm
            else: w[d.scal[idx]['owner']] = xp.asarray([self.W[idx] * cm])
        return dict(P=P, z=xp.zeros(0), alpha=self.A * cm, beta=self.B * cm, w=w, lambdas=xp.zeros(len(w)))


COORD_CLIP_SHANNON = False   # Shannon kernel: curvature = mass, no saturated coordinates, no coordinate clip
ZCAP = 30.          # logit range: a single dual coordinate never moves by more than this in one Newton step
# ---- unified solver parameters (one rule for every problem) ----
EXTRAP = 0.         # warm start: previous dual + EXTRAP x (last dual move), kept only if it lowers Phi_k
ROW_IT = 1          # local Newton steps per row in the row-local elimination before each Newton step
CG_FLOOR = 0.5      # CG stops once the predicted gradient is below CG_FLOOR x inner target (with the EW forcing term)
RIDGE_J = 1e-8      # tiny ridge on the Jacobi diagonal (saturated columns)
LS_CAP = True       # first line-search trial keeps every logit change within ZCAP
PCG_MAX = 100
COORD_CLIP = False
PRECOND_ON_FAIL = True # factor the Schur matrix as PCG preconditioner only when Jacobi-PCG reaches PCG_MAX
PRE_REFRESH = 10       # ... refactor when the preconditioned PCG needs more iterations
SCHUR_SPARSE = 0.05    # sparse LU when the active Schur matrix has at most this fraction of n^2 nonzeros
SUMMABLE = True     # inner target THETA x min(eta_max, previous target)
SLACK = True
SLACK_FIX = True
S0_DELTA = 1e-4   # shared with Phase I (slack_rule.DELTA0)
DELTA_SLACK = 1e-2
GAMMA_RULE = 'scale'
GAMMA_FACTOR = 1.0
SLACK_HANDOFF_FLOOR = True   # floor the handed-off s/V at S0_DELTA
SLACK_WARM_CLIP = True   # first reduced step after a slack Phase I: le multipliers at their positive part
SLACK_HANDOFF = True   #  continue the Phase-I slack mirror at the switch (see _slack_handoff)
import os as _os


TOL_CARRY = np.inf



def _slack_handoff(skx, skv, vx, vv, lev, lex):
    """SLACK_HANDOFF: continue the Phase-I slack mirror at the switch instead of re-seeding it
    from the switch plan. Each Phase-I RowSlack state carries s/V (its floor is FLOOR*V); the reduced centre is
    (s/V)_PhaseI * V_reduced, matched by row count (row-wise rows: m; dense le rows: their number, in order).
    Row-wise arrays may live on the device (CuPy); dense ones are host NumPy."""
    import sys as _sys
    _sr = _sys.modules.get('slack_rule')
    if _sr is None: return
    xq = _sys.modules['cupy'] if type(skx).__module__.startswith('cupy') else np
    for _st in _sr.REPORTS.values():
        ls, lf = _st.log_s, _st.log_floor
        if type(ls).__module__.startswith('cupy'): ls, lf = ls.get(), lf.get()
        rel = np.exp(np.asarray(ls, dtype=float).ravel() - np.asarray(lf, dtype=float).ravel()) * _sr.FLOOR
        if SLACK_HANDOFF_FLOOR: rel = np.maximum(rel, S0_DELTA)
        if lex and rel.size == skx.size: skx[:] = xq.maximum(xq.asarray(rel) * vx, 1e-300)
        elif not (lex and rel.size == skx.size) and lev.any() and rel.size == int(lev.sum()):
            skv[lev] = np.maximum(rel * vv[lev], 1e-300)

def run(fs, tol, deadline, log):
    """Outer loop: joint proximal steps, rho decay with floor, certificate (+ repair)."""
    info = dict(nF0=fs.nF, fraction0=fs.nF / (fs.m * fs.n), screen_seconds=fs.screen_seconds, screen_times=getattr(fs, 'screen_times', None), certificates=[], repairs=[],
                witness=getattr(fs, 'witness', []))
    ev = fs.stats(); t0 = time.monotonic(); fs.last = fs.best = ev['eta_max']
    import screen_fast as _sf; sched = _sf.PriceSchedule()
    if SLACK:
        slack_counts = ('slack_fixed', 'slack_released', 'slack_repairs')
        slack_state = ('_sk', '_slack_fixed', 'prev_y') + slack_counts
        def report_slack():
            info.update({name: getattr(fs, name, 0) for name in slack_counts})

    for k in range(MAX_STEPS):
        if time.monotonic() > deadline: info['stop'] = 'deadline'; break
        saved = (fs.q, fs.A, fs.B, fs.XR, fs.W.copy(), fs.rho); rho_prev = getattr(fs, 'rho_prev', fs.rho)
        if SLACK:
            # Step replaces the slack arrays, so references suffice for rollback.
            saved_slack = {name: getattr(fs, name) for name in slack_state if hasattr(fs, name)}
        global TOL_CARRY
        tol_in = max(1e-13, THETA * min(fs.best, TOL_CARRY)); TOL_CARRY = tol_in
        newton_step = 0
        for attempt in range(RETREATS + 1):
            fs.step(tol_in); newton_step += fs.newton
            bad = not np.isfinite(fs.inner_err) or fs.inner_err > INNER_FAIL * max(tol_in, 1e-8)
            if REJECT and fs.newton >= NEWTON_MAX: bad = True
            if not bad: break
            last = attempt == RETREATS or (fs.rho >= rho_prev and not REJECT)
            if last and FAIL_GO and np.isfinite(fs.inner_err):
                info['failed_steps'] = info.get('failed_steps', 0) + 1; break
            fs.q, fs.A, fs.B, fs.XR, w_, _ = saved; fs.W = w_.copy(); fs.it -= 1
            if SLACK:
                for name in slack_state:
                    if name in saved_slack: setattr(fs, name, saved_slack[name])
                    elif hasattr(fs, name): delattr(fs, name)
                fs.pre = None
            if last:
                info['stop'] = 'inner failed'; break
            fs.rho = fs.rho * RETREAT_FACTOR if REJECT else float(np.sqrt(fs.rho * rho_prev)); info['retreats'] = info.get('retreats', 0) + 1
        if info.get('stop') == 'inner failed': break
        decay = DECAY if newton_step <= NQ_SLOW else DECAY_SLOW
        fs.rho_prev = fs.rho
        ev = fs.stats(); fs.last = ev['eta_max']; fs.best = min(fs.best, fs.last)   # inner tolerance never loosens
        log.append(dict(t=time.monotonic() - t0, it=fs.it, rho=fs.rho, nF=fs.nF, newton=newton_step, pcg=fs.pcg, sweeps=getattr(fs, 'sweeps', 0),
                        nls=fs.nls, inner=fs.inner_err, **{k_: ev[k_] for k_ in ('eta_max', 'eta_p', 'eta_d', 'eta_g')}))
        if not np.isfinite(ev['eta_max']): info['stop'] = 'nonfinite'; break
        if ev['eta_max'] <= tol:
            t_ = _tick(fs.xp); cert = fs.stats(dense=True); _acc('certificate', t_, fs.xp)
            info['certificates'].append(dict(it=fs.it, restricted=ev['eta_max'], dense=cert['eta_max']))
            if cert['eta_max'] <= tol:
                if SLACK: report_slack()
                info.update(stop='certified', steps=fs.it, nF=fs.nF, times=dict(TIMES), pricing=dict(priced=sched.priced, skipped=sched.skipped)); return True, info
            added, dropped, smin = fs.repair(); info['repairs'].append(dict(it=fs.it, added=added, nF=fs.nF))
        elif PRICE_EVERY and fs.it % PRICE_EVERY == 0:
            price = sched.due(fs.it)
            t_ = _tick(fs.xp); added, dropped, smin = fs.repair(shrink=SHRINK > 0 and fs.rho <= SHRINK_RHO, price=price); _acc('pricing', t_, fs.xp); TIMES['pricing_dense' if price else 'pricing_fonly'] = TIMES.get('pricing_dense' if price else 'pricing_fonly', 0.) + _tick(fs.xp) - t_
            if price: sched.done(fs.it, added)
            if added or dropped: info['repairs'].append(dict(it=fs.it, added=added, dropped=dropped, smin=smin, nF=fs.nF))
            if added and LOGCAP:
                # the bump never lifts rho above the Phase-I rho (a garbage dual must not drive rho up without bound)
                fs.rho = max(fs.rho * decay, min(abs(smin) / LOGCAP, max(fs.rho, fs.rho0))) / decay
        fs.rho = max(RHO_FLOOR, fs.rho * decay)
    if SLACK: report_slack()
    info.update(stop=info.get('stop', 'max_steps'), steps=fs.it, nF=fs.nF, times=dict(TIMES), pricing=dict(priced=sched.priced, skipped=sched.skipped))
    return False, info
