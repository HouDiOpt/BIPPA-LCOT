"""Plain-OT fast path for the M4 Phase I (unbounded Shannon kernel, no side rows, I1 start).

Scaling form.  For a fixed proximal weight T the plan of any state (la, lb, T) is
    P_ij = exp(la_i + lb_j - T C_ij) = K_ij exp(M_i + dla_i + dlb_j),
with K_ij = exp(fa_i + fb_j - T C_ij - M_i) built once from a reference state (fa, fb) (row maxima M_i, so K <= 1)
and dla = la - fa, dlb = lb - fb.  The row and column log-sum-exp of every marginal projection then become one
matrix-vector product with K, and the KKT statistics one pass over K and C without exponentials.  K is rebuilt
when T changes (once per Phase-I step) or when a product loses scale (a log-sum smaller than 1e-200 relative to
its shift, i.e. possible underflow); after a failed rebuild the exact log-sum-exp projection is used.  Iterates
equal those of the log-domain kernel up to rounding; the same convergence criteria apply.
install(en) is applied only to an unbounded vector engine without side rows and without an anchor.
Enabled on Linux x86-64; other platforms use the portable path."""
import ctypes, hashlib, os, subprocess
from pathlib import Path
import numpy as np
from native_library import LINUX_X86

TINY = 1e-200
_LIB = None
INFO = dict(builds=0, fallbacks=0, refreshes=0)


def enabled():
    return LINUX_X86


def lib():
    global _LIB
    if _LIB is None:
        src = Path(__file__).with_name('otfast.cpp'); key = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
        cache = Path('/tmp') / ('lcot34-native-' + str(os.getuid())); cache.mkdir(exist_ok=True)
        so = cache / f'otfast-{key}.so'
        if not so.exists():
            tmp = cache / f'otfast-{key}.{os.getpid()}.so'
            subprocess.run(['g++', '-O3', '-march=native', '-std=c++17', '-fopenmp-simd', '-fno-math-errno', '-fno-trapping-math',
                            '-mprefer-vector-width=512', '-fPIC', '-shared', str(src), '-o', str(tmp)], check=True)
            tmp.replace(so)
        _LIB = ctypes.CDLL(str(so))
    return _LIB


_GPU_SRC = r'''
extern "C" __global__ void okmax(const double* C,const double* la,const double* lb,double T,int n,double* K,double* M){
 int i=blockIdx.x,t=threadIdx.x;__shared__ double s[256];double mx=-1e308;long o=(long)i*n;double li=la[i];
 for(int j=t;j<n;j+=256){double e=li+lb[j]-T*C[o+j];K[o+j]=e;mx=fmax(mx,e);}
 s[t]=mx;__syncthreads();for(int d=128;d;d/=2){if(t<d)s[t]=fmax(s[t],s[t+d]);__syncthreads();}
 mx=s[0];for(int j=t;j<n;j+=256)K[o+j]=exp(K[o+j]-mx);if(!t)M[i]=mx;}
extern "C" __global__ void ostats(const double* K,const double* C,const double* u,const double* v,const double* al,
 const double* be,double scale,int n,double* out,double* col){
 int i=blockIdx.x,t=threadIdx.x;long o=(long)i*n;double ui=u[i],ai=al[i];
 double x[7]={0,0,0,0,0,0,0};
 for(int j=t;j<n;j+=256){double P=ui*K[o+j]*v[j];double raw=scale*(C[o+j]+ai+be[j]);double ps=P*raw;double ng=fmin(raw,0.);
  x[0]+=P;x[1]+=P*C[o+j];x[2]+=ps*ps;x[3]+=P*P;x[4]+=ng*ng;x[5]=fmax(x[5],fabs(ps));x[6]=fmax(x[6],-ng);atomicAdd(col+j,P);}
 __shared__ double s[7][256];for(int h=0;h<7;h++)s[h][t]=x[h];__syncthreads();
 for(int d=128;d;d/=2){if(t<d)for(int h=0;h<7;h++)s[h][t]=h>=5?fmax(s[h][t],s[h][t+d]):s[h][t]+s[h][t+d];__syncthreads();}
 if(!t){double* r=out+(long)i*13;for(int h=0;h<13;h++)r[h]=0.;r[0]=s[0][0];r[1]=scale*s[1][0];r[3]=s[2][0];r[4]=s[3][0];
  r[9]=s[5][0];r[11]=s[6][0];r[12]=s[4][0];}}
'''
_GK = None


def _gk():
    global _GK
    if _GK is None:
        import cupy as cp
        mod = cp.RawModule(code=_GPU_SRC, options=('--std=c++11',))
        _GK = (mod.get_function('okmax'), mod.get_function('ostats'))
    return _GK


def warm(gpu):
    """Compile / load the kernels before the clock."""
    if gpu: _gk()
    else: lib()


def supported(en):
    k = getattr(en, 'k', None)
    return (enabled() and k is not None and not k.finite and not k.rows and not getattr(k, 'generic_side34', False)
            and getattr(en.q, 'anchor', None) is None and en.cfg.get('initial') == 'I1')


def _p(x):
    return ctypes.c_void_p(x.ctypes.data)


class OTFast:
    def __init__(self, en):
        k = en.k; self.k = k; self.xp = xp = k.xp; self.gpu = k.gpu; self.m, self.n = k.m, k.n
        self.K = xp.empty((k.m, k.n)); self.M = xp.empty(k.m); self.T = None; self.fa = self.fb = None
        self.exact_project = k.project; self.exact_stats = k.stats
        self.cost_norm = None
        if self.gpu: self.st = xp.empty((k.m, 13)); self.col = xp.zeros(k.n)
        else: self.st = np.empty((k.m, 13)); self.col = np.zeros(k.n)

    # reference kernel ---------------------------------------------------------------------------------------
    def build(self, state):
        k = self.k; xp = self.xp; la = xp.ascontiguousarray(state.la, dtype=xp.float64); lb = xp.ascontiguousarray(state.lb, dtype=xp.float64)
        if self.gpu:
            kmax, _ = _gk(); kmax((self.m,), (256,), (k.C, la, lb, np.float64(state.T), np.int32(self.n), self.K, self.M))
        else:
            lib().okbuild(_p(k.C), _p(la), _p(lb), ctypes.c_double(state.T), self.m, self.n, _p(self.K), _p(self.M))
        self.T = state.T; self.fa = la.copy(); self.fb = lb.copy(); INFO['builds'] += 1

    def _lse(self, state, axis):
        """log sum_j exp(la_i + lb_j - T C_ij) (axis 1) or over i (axis 0); None when the product loses scale."""
        xp = self.xp; dla = state.la - self.fa; dlb = state.lb - self.fb
        if axis == 1:
            t = float(dlb.max()); s = self.K @ xp.exp(dlb - t); shift = self.M + dla + t
        else:
            w = self.M + dla; t = float(w.max()); s = xp.exp(w - t) @ self.K; shift = dlb + t
        if not bool(xp.all(s > TINY)) or not bool(xp.all(xp.isfinite(s))): return None
        return shift + xp.log(s)

    def lse(self, state, axis):
        if self.T is None or state.T != self.T or state.sw or state.anchor is not None:
            self.build(state)
        out = self._lse(state, axis)
        if out is None:
            INFO['refreshes'] += 1; self.build(state); out = self._lse(state, axis)
        return out

    def project(self, state, target, axis, initial, deadline):
        out = self.lse(state, axis)
        if out is None:
            INFO['fallbacks'] += 1; return self.exact_project(state, target, axis, initial, deadline)
        return self.xp.log(target) - out

    def stats(self, state, moments=False):
        if moments: return self.exact_stats(state, moments)
        rr = self.lse(state, 1); cc = self.lse(state, 0)
        if rr is None or cc is None:
            INFO['fallbacks'] += 1; return self.exact_stats(state, moments)
        xp = self.xp; return xp.exp(rr), xp.exp(cc), [], xp.zeros(self.n), xp.zeros(())

    def scaling(self, state):
        """u, v with P = u_i K_ij v_j, or None (scale out of range)."""
        xp = self.xp
        if self.T is None or state.T != self.T: self.build(state)
        lu = self.M + state.la - self.fa; lv = state.lb - self.fb
        h = (float(lu.max()) - float(lv.max())) / 2; g = float(lu.max()) - h
        if not np.isfinite(g) or g > 300: return None
        return xp.exp(lu - h), xp.exp(lv + h)

    # statistics (cheap.observe + balance_stats.balance, unbounded and no side rows) --------------------------
    def balance(self, en):
        k = self.k; xp = self.xp; scale = en.objective_scale
        uv = self.scaling(en.q)
        if uv is None:
            INFO['fallbacks'] += 1; return None
        u, v = uv; al = xp.ascontiguousarray(en.a, dtype=xp.float64); be = xp.ascontiguousarray(en.b, dtype=xp.float64)
        st, col = self.st, self.col
        if self.gpu:
            _, kst = _gk(); col.fill(0)
            kst((self.m,), (256,), (self.K, k.C, u, v, al, be, np.float64(scale), np.int32(self.n), st, col))
        else:
            lib().ostats(_p(self.K), _p(k.C), _p(u), _p(v), _p(al), _p(be), ctypes.c_double(scale), self.m, self.n, _p(st), _p(col))
        if self.cost_norm is None: self.cost_norm = float(xp.linalg.norm(k.C)) * scale
        en._kkt23 = (st, col, None); en._cost_norm23 = self.cost_norm
        rm = xp.concatenate((st[:, 0] - k.a, col - k.b)); rhs = xp.concatenate((k.a, k.b))
        sums = st.sum(0)
        vals = xp.stack([xp.linalg.norm(rm) / (1 + xp.linalg.norm(rhs)), sums[1], -scale * (k.a @ en.a + k.b @ en.b),
                         xp.sqrt(sums[12]), xp.sqrt(sums[3])])
        em, po, dobj, neg, comp = map(float, k.host(vals))
        ed = neg / (1 + self.cost_norm); eg = abs(po - dobj) / (1 + abs(po) + abs(dobj))
        en._dual_bound23 = dobj
        return dict(pobj=po, dobj=dobj, eta_p=em, eta_d=ed, eta_g=eg, eta_max=max(em, ed, eg), complementarity_l2=comp)

    def point(self, en):
        """Dense plan and multipliers (Vector.point layout), plan from the scaling form."""
        k = self.k; uv = self.scaling(en.q)
        if uv is None: return None
        u, v = uv; sc = en.objective_scale
        if self.gpu:
            P = u[:, None] * self.K * v[None, :]
        else:
            P = np.empty((self.m, self.n)); lib().oplan(_p(self.K), _p(u), _p(v), self.m, self.n, _p(P))
        return dict(P=P, alpha=k.host(en.a) * sc, beta=k.host(en.b) * sc, w=[], z=np.zeros(0), lambdas=np.zeros(0))

    def release(self):
        self.K = None; self.T = None


def install(en):
    if not supported(en): return None
    f = OTFast(en); en.k.ot_fast = f
    en.k.project = f.project; en.k.stats = f.stats
    return f
