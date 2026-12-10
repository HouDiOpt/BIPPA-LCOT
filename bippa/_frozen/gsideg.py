"""GPU kernels for a bounded model with procedural scalar side rows.

Same iteration as generic_side.solve / vector.qblock; implementation changes only:
  - qblock(state) = la 1^T + 1 lb^T + G with G = -T C + sum_k sw_k D'_k cached per (T, sw, coordinates);
  - the side-dual evaluation is one fused CUDA kernel: D'_k generated in registers (PCG64 replay for uniform rows, l1 /
    sqeuclidean from coordinates, centring shifts on the fly), per-block partial sums reduced deterministically.
Rows supported: kind 'uniform' (procedural_rows LazyRow with pcg_gpu.Uniform) and 'geo' (l1 / sqeuclidean, dim <= 4), R <= 8.
"""
import os
import time
import numpy as np


def _slack_p1():
    """Slack kernel in Phase I (always on in this package; see slack_rule.SLACK_P1)."""
    import slack_rule
    return slack_rule.enabled()

TIMES = dict(gfill=0., geval=0., calls=0)
CH = 32          # columns per thread
NT = 128         # threads per block
SRC = r'''
struct u128{unsigned long long hi,lo;};
__device__ __forceinline__ u128 mul(u128 a,u128 b){u128 r;r.lo=a.lo*b.lo;r.hi=__umul64hi(a.lo,b.lo)+a.lo*b.hi+a.hi*b.lo;return r;}
__device__ __forceinline__ u128 add(u128 a,u128 b){u128 r;r.lo=a.lo+b.lo;r.hi=a.hi+b.hi+(r.lo<a.lo);return r;}
__device__ __forceinline__ double outd(u128 s){unsigned long long x=s.hi^s.lo;unsigned rot=(unsigned)(s.hi>>58);
 x=(x>>rot)|(x<<((64-rot)&63));return (double)(x>>11)*(1.0/9007199254740992.0);}
__device__ __forceinline__ u128 jump(u128 s,unsigned long long t,const unsigned long long* T){
 for(int b=0;t;b++,t>>=1)if(t&1){u128 M={T[4*b],T[4*b+1]},C={T[4*b+2],T[4*b+3]};s=add(mul(M,s),C);}
 return s;}
#define RMAX 8
// row descriptors: kind[k] 0 uniform (s0h, s0l, off in pcg[3k..]), 1 l1, 2 sqeuclid (coords gx[k], gy[k], dim gd[k]); scale[k]
struct Rows{int R;int kind[RMAX];unsigned long long s0h[RMAX],s0l[RMAX],off[RMAX];double scale[RMAX];
 const double* gx[RMAX];const double* gy[RMAX];int gd[RMAX];};
// descriptor arrays: kind (R), pcg (3R: s0h, s0l, off), scale (R), gptr (2R device pointers), gd (R)
__device__ __forceinline__ Rows load(int R,const int* kind,const unsigned long long* pcg,const double* scale,const unsigned long long* gptr,const int* gd){
 Rows Q;Q.R=R;for(int k=0;k<R;k++){Q.kind[k]=kind[k];Q.s0h[k]=pcg[3*k];Q.s0l[k]=pcg[3*k+1];Q.off[k]=pcg[3*k+2];Q.scale[k]=scale[k];
  Q.gx[k]=(const double*)gptr[2*k];Q.gy[k]=(const double*)gptr[2*k+1];Q.gd[k]=gd[k];}return Q;}
__device__ __forceinline__ void coeffs(const Rows& Q,const unsigned long long* T,int i,int j0,int n,u128* st){
 for(int k=0;k<Q.R;k++)if(Q.kind[k]==0){u128 s={Q.s0h[k],Q.s0l[k]};st[k]=jump(s,Q.off[k]+(unsigned long long)i*n+j0,T);}
}
__device__ __forceinline__ double geo(const Rows& Q,int k,int i,int j){
 const double* x=Q.gx[k]+(long long)i*Q.gd[k];const double* y=Q.gy[k]+(long long)j*Q.gd[k];double v=0.;
 if(Q.kind[k]==1){for(int d=0;d<Q.gd[k];d++)v+=fabs(x[d]-y[d]);return v*Q.scale[k];}
 double xx=0.,yy=0.,xy=0.;for(int d=0;d<Q.gd[k];d++){xx+=x[d]*x[d];yy+=y[d]*y[d];xy+=x[d]*y[d];}
 v=xx+yy-2*xy;return (v>0?v:0.)*Q.scale[k];}
// D'_k(i,j) for the CH columns of this thread, in order (st advanced in place)
extern "C" __global__ void geval(int m,int n,int R_,const int* kind_,const unsigned long long* pcg_,const double* scale_,const unsigned long long* gptr_,const int* gd_,const unsigned long long* T,const double* la,const double* lb,const double* G,
 const double* rp,const double* cc,const double* x,const double* lua,const double* lub,const double* ca,const double* b,int cen,
 int want,double* part,double* ccol){
 Rows Q=load(R_,kind_,pcg_,scale_,gptr_,gd_);const int R=Q.R;const int NP=2+RMAX+RMAX*(RMAX+1)/2;
 int i=blockIdx.y;int t=threadIdx.x;int j0=(blockIdx.x*blockDim.x+t)*%(CH)d;
 double acc[NP];for(int h=0;h<NP;h++)acc[h]=0.;
 if(j0<n){
  u128 st[RMAX];coeffs(Q,T,i,j0,n,st);u128 M={T[0],T[1]},I={T[2],T[3]};
  double li=la[i],lu=lua[i],ci=ca[i];const double* g=G+(long long)i*n;
  double rpi[RMAX];for(int k=0;k<R;k++)rpi[k]=cen?rp[(long long)k*m+i]:0.;
  int je=j0+%(CH)d<n?j0+%(CH)d:n;
  for(int j=j0;j<je;j++){
   double d[RMAX];double s=0.;
   for(int k=0;k<R;k++){double v;
    if(Q.kind[k]==0){st[k]=add(mul(M,st[k]),I);v=outd(st[k])*Q.scale[k];}else v=geo(Q,k,i,j);
    if(cen)v=v-rpi[k]-cc[(long long)k*n+j];d[k]=v;s+=x[k]*v;}
   double z=(li+lb[j]+g[j])-s-(lu+lub[j]),U=ci*b[j];
   double ez=exp(-fabs(z)),p=z>=0?1./(1.+ez):ez/(1.+ez),P=U*p;
   acc[0]+=U*((z>0?z:0.)+log1p(ez));acc[1]+=P;
   for(int k=0;k<R;k++)acc[2+k]+=d[k]*P;
   double w=P*(1.-p);int h=2+RMAX;for(int k=0;k<R;k++){double tk=d[k]*w;for(int l=0;l<=k;l++)acc[h++]+=tk*d[l];}
   if(want)atomicAdd(ccol+j,P);
  }
 }
 __shared__ double sh[%(NT)d];
 for(int h=0;h<NP;h++){sh[t]=acc[h];__syncthreads();
  for(int o=%(NT)d/2;o;o>>=1){if(t<o)sh[t]+=sh[t+o];__syncthreads();}
  if(!t)part[((long long)i*gridDim.x+blockIdx.x)*NP+h]=sh[0];__syncthreads();}
}
// G = -T C + sum_k sw_k D'_k on rows r0..r0+nr (full columns)
extern "C" __global__ void gfill(int m,int n,int r0,int R_,const int* kind_,const unsigned long long* pcg_,const double* scale_,const unsigned long long* gptr_,const int* gd_,const unsigned long long* T,double Tc,const double* C,const double* sw,
 const double* rp,const double* cc,int cen,double* G){
 Rows Q=load(R_,kind_,pcg_,scale_,gptr_,gd_);const int R=Q.R;int i=r0+blockIdx.y;int j0=(blockIdx.x*blockDim.x+threadIdx.x)*%(CH)d;if(j0>=n)return;
 u128 st[RMAX];coeffs(Q,T,i,j0,n,st);u128 M={T[0],T[1]},I={T[2],T[3]};
 double rpi[RMAX];for(int k=0;k<R;k++)rpi[k]=cen?rp[(long long)k*m+i]:0.;
 int je=j0+%(CH)d<n?j0+%(CH)d:n;
 for(int j=j0;j<je;j++){double v0=-Tc*C[(long long)i*n+j];
  for(int k=0;k<R;k++){double v;
   if(Q.kind[k]==0){st[k]=add(mul(M,st[k]),I);v=outd(st[k])*Q.scale[k];}else v=geo(Q,k,i,j);
   if(cen)v=v-rpi[k]-cc[(long long)k*n+j];v0+=sw[k]*v;}
  G[(long long)i*n+j]=v0;}
}
''' % dict(CH=CH, NT=NT)

SCALE_SRC = r'''
// Row/column-tile extrema of the same centred coefficients used by geval.
extern "C" __global__ void gscale(int m, int n, int R_, const int* kind_, const unsigned long long* pcg_,
 const double* scale_, const unsigned long long* gptr_, const int* gd_, const unsigned long long* T,
 const double* rp, const double* cc, double* bounds) {
    Rows Q = load(R_, kind_, pcg_, scale_, gptr_, gd_);
    int i = blockIdx.y, t = threadIdx.x;
    int j0 = (blockIdx.x * blockDim.x + t) * %(CH)d;
    double lo[RMAX], hi[RMAX], rpi[RMAX];
    for (int k = 0; k < RMAX; ++k) {
        lo[k] = CUDART_INF;
        hi[k] = -CUDART_INF;
        rpi[k] = rp[(long long)k * m + i];
    }
    if (j0 < n) {
        u128 st[RMAX];
        coeffs(Q, T, i, j0, n, st);
        u128 M = {T[0], T[1]}, I = {T[2], T[3]};
        int end = j0 + %(CH)d < n ? j0 + %(CH)d : n;
        for (int j = j0; j < end; ++j) {
            for (int k = 0; k < RMAX; ++k) {
                double v;
                if (Q.kind[k] == 0) {
                    st[k] = add(mul(M, st[k]), I);
                    v = outd(st[k]) * Q.scale[k];
                } else {
                    v = geo(Q, k, i, j);
                }
                v = v - rpi[k] - cc[(long long)k * n + j];
                lo[k] = fmin(lo[k], v);
                hi[k] = fmax(hi[k], v);
            }
        }
    }
    __shared__ double lows[%(NT)d], highs[%(NT)d];
    double* tile = bounds + ((long long)i * gridDim.x + blockIdx.x) * (2 * RMAX);
    for (int k = 0; k < RMAX; ++k) {
        lows[t] = lo[k];
        highs[t] = hi[k];
        __syncthreads();
        for (int offset = %(NT)d / 2; offset > 0; offset >>= 1) {
            if (t < offset) {
                lows[t] = fmin(lows[t], lows[t + offset]);
                highs[t] = fmax(highs[t], highs[t + offset]);
            }
            __syncthreads();
        }
        if (!t) {
            tile[k] = lows[0];
            tile[RMAX + k] = highs[0];
        }
        __syncthreads();
    }
}
''' % dict(CH=CH, NT=NT)
_M = None


def applies(en):
    k = getattr(en, 'k', None)
    if k is None or not k.gpu or not getattr(k, 'finite', False) or not getattr(k, 'generic_side34', False): return False
    if getattr(k, 'centring', {}).get('kind') != 'scalar' or len(k.rows) > 8: return False
    from procedural_rows import LazyRow
    return all(isinstance(k.operator_cache34[j], LazyRow) or k.operator_cache34[j] is None for j in range(len(k.rows)))


def install(en, pb):
    if not applies(en): return False
    import cupy as cp
    global _M
    R_ = len(en.k.rows)
    if _M is None or _M[0] != R_:
        # compile with RMAX = R and a compile-time row count in geval, so that the per-thread sums
        # (2 + R + R(R+1)/2 doubles) stay in registers instead of local memory (same arithmetic)
        src = SRC.replace('#define RMAX 8', '#define RMAX %d' % R_).replace('const int R=Q.R;', 'const int R=RMAX;')
        assert src != SRC
        _M = (R_, cp.RawModule(code=src, options=('--std=c++11',)))
    kev, kfill = _M[1].get_function('geval'), _M[1].get_function('gfill')
    k = en.k; m, n = k.m, k.n; R = len(k.rows)
    import procedural_rows
    lazy = procedural_rows.engine_rows(pb, cp)               # LazyRow per row (uniform and geo)
    gen = procedural_rows.generator(pb, cp)

    kind = np.zeros(R, np.int32); pcg = np.zeros(3 * R, np.uint64); scl = np.zeros(R); gptr = np.zeros(2 * R, np.uint64); gd = np.zeros(R, np.int32)
    keep = []; T = None
    for j, L in enumerate(lazy):
        assert L is not None
        if L.kind == 'uniform':
            g = gen.mats[j]; kind[j] = 0; pcg[3 * j] = g['s0h']; pcg[3 * j + 1] = g['s0l']; pcg[3 * j + 2] = g['off']; scl[j] = g['scale']; T = g['T']
        else:
            kind[j] = 1 if L.geo == 'l1' else 2; x = cp.ascontiguousarray(L.x); y = cp.ascontiguousarray(L.y); keep += [x, y]
            gptr[2 * j] = x.data.ptr; gptr[2 * j + 1] = y.data.ptr; gd[j] = x.shape[1]; scl[j] = L.f
    D_ = (np.int32(R), cp.asarray(kind), cp.asarray(pcg), cp.asarray(scl), cp.asarray(gptr), cp.asarray(gd))
    if T is None: T = cp.zeros(256, dtype=cp.uint64)
    # one jump table serves all uniform rows (same seed); assert it
    seeds = {int(gen.mats[j]['s0h']) << 64 | int(gen.mats[j]['s0l']) for j in gen.mats}
    assert len(seeds) <= 1, 'gsideg: uniform rows with different seeds'
    spec = k.centring
    rp = cp.ascontiguousarray(cp.stack([sh[0] for sh in spec['shifts']])); cc = cp.ascontiguousarray(cp.stack([sh[1] for sh in spec['shifts']]))
    C = k.C; a = cp.ascontiguousarray(k.a); b = cp.ascontiguousarray(k.b); ca = float(k.capacity) * a; lua = cp.log(ca); lub = cp.log(b)
    nb = (n + NT * CH - 1) // (NT * CH); NP = 2 + R + R * (R + 1) // 2   # RMAX = R
    cache = {}

    def mode():
        return k.side_block is spec['centred']

    def G(state):
        cen = mode(); sw = tuple(float(cp.asnumpy(cp.asarray(v)).ravel()[0]) for v in state.sw); key = (float(state.T), sw, cen)
        if key not in cache:
            t = time.monotonic()
            while len(cache) >= 1: cache.pop(next(iter(cache)))         # one 8 m n-byte cache (device memory)
            g = cp.empty((m, n)); swa = cp.asarray(np.array(sw))
            for r0 in range(0, m, 4096):
                nr = min(4096, m - r0)
                kfill((nb, nr), (NT,), (np.int32(m), np.int32(n), np.int32(r0)) + D_ + (T, np.float64(state.T), C, swa, rp, cc, np.int32(cen), g))
            cp.cuda.Device().synchronize(); cache[key] = g; TIMES['gfill'] += time.monotonic() - t
        return cache[key]
    orig_q = k.qblock

    def qblock(state, rs, cs):
        if state.anchor is not None or len(state.sw) != R: return orig_q(state, rs, cs)
        g = G(state)
        return state.la[rs, None] + state.lb[None, cs] + g[rs, cs]
    k.qblock = qblock
    k.gsideg_ctx = dict(G=G, D=D_, T=T, lua=lua, lub=lub, ca=ca, b=b)   # shared with gfuse_g
    side = en.side; le = np.array([r.sense == 'le' for r in k.rows]); rhs = np.concatenate([cp.asnumpy(cp.asarray(r.rhs, dtype=float)) for r in k.rows])
    part = cp.empty((m * nb, NP))
    use_slack = False
    if _slack_p1():
        import slack_rule

        use_slack = slack_rule.enabled() and bool(le.any())
    if use_slack:
        indices = np.flatnonzero(le)
        diagonal = (indices, indices)
    slack_state = None
    slack_params = None

    def slack_scales():
        # C multiplies -T in gfill. The centred procedural rows multiply
        # -x in geval. Use their max-absolute norms and the centred RHS here.
        pre = SRC.split('extern "C" __global__ void geval', 1)[0]
        pre = pre.replace('#define RMAX 8', '#define RMAX %d' % R)
        module = cp.RawModule(code='#include <math_constants.h>\n' + pre + SCALE_SRC, options=('--std=c++11',))
        bounds = cp.empty((m, nb, 2, R))
        module.get_function('gscale')((nb, m), (NT,), (np.int32(m), np.int32(n)) + D_ + (T, rp, cc, bounds))
        row_mins = bounds[:, :, 0, :].min(axis=1)
        row_maxs = bounds[:, :, 1, :].max(axis=(0, 1))
        row_norms = cp.maximum(cp.abs(row_mins.min(axis=0)), cp.abs(row_maxs))
        cost_extrema, norms, min_sums = np.split(
            cp.asnumpy(cp.concatenate((cp.stack((C.min(), C.max())), row_norms, a @ row_mins))),
            (2, 2 + R))
        cost_norm = max(abs(float(cost_extrema[0])), abs(float(cost_extrema[1])))
        norms = norms[indices]
        if not np.isfinite(cost_norm) or cost_norm <= 0 or not np.all(np.isfinite(norms) & (norms > 0)):
            raise ValueError('gsideg slack requires finite nonzero cost and inequality row norms')
        c = rhs[indices]
        return c, slack_rule.scale_v(np, c, min_sums[indices]), cost_norm / norms

    def solve_slack(evaluate, v):
        nonlocal slack_state, slack_params
        log_s = getattr(en, '_gsideg_log_s', None)
        at_zero = None
        if log_s is None:
            if slack_params is None:
                slack_params = slack_scales()
            c, V, gamma = slack_params
            at_zero = evaluate(np.zeros(R))
            initial = slack_rule.RowSlack(np, c, at_zero[0][indices] + c, V, gamma)
            if slack_state is None:
                slack_state = initial
                slack_rule.register('gsideg', slack_state)
            else:
                # start_rule restored the engine snapshot. Keep the trial's statistics.
                slack_state.log_s = initial.log_s
        else:
            slack_state.log_s = log_s

        def evaluate_slack(x, evaluated=None):
            f, H, value, _, _ = evaluate(x) if evaluated is None else evaluated
            with np.errstate(over='ignore'):
                s = slack_state.value(x[indices])
                f[indices] += s
                H[diagonal] += s / slack_state.gamma
                value += float(slack_state.gamma @ s)
            return f, H, value

        f, H, value = evaluate_slack(v, at_zero if not v.any() else None)
        backtracks = 0
        for iteration in range(160):
            abs_f = float(np.max(np.abs(f)))
            if abs_f <= 1e-11:
                break
            reg = 1e-14 * max(float(np.max(np.abs(np.diag(H)), initial=0)), 1e-300)
            try:
                direction = np.linalg.solve(H + np.eye(len(H)) * reg, f)
            except np.linalg.LinAlgError:
                direction = np.linalg.lstsq(H, f, rcond=1e-14)[0]
            radius = 1. + float(np.max(np.abs(v), initial=0.))
            if not np.isfinite(direction).all() or float(f @ direction) <= 0:
                direction = f.copy()
                magnitude = float(np.max(np.abs(direction), initial=0.))
                if magnitude > 0:
                    direction *= radius / magnitude
            magnitude = float(np.max(np.abs(direction), initial=0.))
            if magnitude > radius:
                direction *= radius / magnitude
            step = 1.
            for line in range(40):
                trial = v + step * direction
                new_f, new_H, new_value = evaluate_slack(trial)
                slope = float((-f) @ (trial - v))
                if slope <= 0 and float(new_value) <= float(value) + 1e-4 * slope + 2e-15 * max(1., abs(float(value))):
                    v, f, H, value = trial, new_f, new_H, new_value
                    break
                step *= .5
                backtracks += 1
            else:
                raise RuntimeError('General side Newton line search failed')
        else:
            raise RuntimeError('General side Newton did not converge')
        _, _, _, rr, cc_ = evaluate(v, want=True)
        marginal = float(cp.linalg.norm(cp.concatenate((rr - k.a, cc_ - k.b)))) / (1 + float(cp.linalg.norm(cp.concatenate((k.a, k.b)))))
        k.primal_screen31 = max(marginal, float(np.linalg.norm(f) / (1 + np.linalg.norm(rhs))))
        side.last_root_stats = [dict(iterations=iteration + 1, backtracks=backtracks, residual=abs_f,
                                     method='coupled scalar slack Newton (fused GPU)')]
        answer = cp.asarray(v)
        slack_state.commit(v[indices], abs_f, iteration + 1)
        # commit replaces log_s, so start_rule's shallow engine snapshot can restore it.
        en._gsideg_log_s = slack_state.log_s
        return [answer[j:j + 1] for j in range(R)]

    def solve(base, w, deadline):
        assert mode()
        if use_slack:
            v = cp.asnumpy(cp.concatenate([cp.asarray(x_, dtype=float).ravel() for x_ in w]))
        else:
            count = R; v = np.concatenate([cp.asnumpy(cp.asarray(x_, dtype=float)).ravel() for x_ in w]); v = np.where(le, np.maximum(v, 0), v)
        g = G(base); la = cp.ascontiguousarray(base.la); lb = cp.ascontiguousarray(base.lb)
        def evaluate(x, want=False):
            if time.monotonic() >= deadline: raise TimeoutError('General side Newton deadline')
            t = time.monotonic(); xd = cp.asarray(np.ascontiguousarray(x, dtype=float)); ccol = cp.zeros(n) if want else cp.zeros(1)
            kev((nb, m), (NT,), (np.int32(m), np.int32(n)) + D_ + (T, la, lb, g, rp, cc, xd, lua, lub, ca, b, np.int32(1), np.int32(1 if want else 0),
                                 part, ccol))
            p = part.reshape(m, nb, NP).sum(1)                      # per row
            tot = cp.asnumpy(p.sum(0)); rr = p[:, 1] if want else None
            f = tot[2:2 + R]; H = np.zeros((R, R)); h = 2 + R
            for k_ in range(R):
                for l_ in range(k_ + 1): H[k_, l_] = H[l_, k_] = tot[h]; h += 1
            TIMES['geval'] += time.monotonic() - t; TIMES['calls'] += 1
            return f - rhs, H, float(rhs @ x) + float(tot[0]), rr, (ccol if want else None)
        if use_slack:
            return solve_slack(evaluate, v)
        f, H, value, rr, cc_ = evaluate(v); backtracks = 0
        for iteration in range(160):
            projected = np.where(le, v - np.maximum(v + f, 0), -f)
            if float(np.max(np.abs(projected))) <= 1e-11: break
            active = (~le) | (v > 0) | (f > 0)
            direction = np.zeros(count); block = H[np.ix_(active, active)]
            reg = 1e-14 * max(float(np.max(np.abs(np.diag(block)), initial=0)), 1e-300)
            try: direction[active] = np.linalg.solve(block + np.eye(len(block)) * reg, f[active])
            except np.linalg.LinAlgError: direction[active] = np.linalg.lstsq(block, f[active], rcond=1e-14)[0]
            radius = 1. + float(np.max(np.abs(v), initial=0.))
            if not np.isfinite(direction).all() or float(f @ direction) <= 0:
                direction = np.where(active, f, 0.)
                magnitude = float(np.max(np.abs(direction), initial=0.))
                if magnitude > 0: direction *= radius / magnitude
            magnitude = float(np.max(np.abs(direction), initial=0.))
            if magnitude > radius: direction *= radius / magnitude
            step = 1.
            for line in range(40):
                trial = v + step * direction; trial = np.where(le, np.maximum(trial, 0), trial)
                new_f, new_H, new_value, _, _ = evaluate(trial)
                slope = float((-f) @ (trial - v))
                if slope <= 0 and float(new_value) <= float(value) + 1e-4 * slope + 2e-15 * max(1., abs(float(value))):
                    v, f, H, value = trial, new_f, new_H, new_value; break
                step *= .5; backtracks += 1
            else: raise RuntimeError('General side Newton line search failed')
        else: raise RuntimeError('General side Newton did not converge')
        _, _, _, rr, cc_ = evaluate(v, want=True)
        violations = np.where(le, np.maximum(f, 0), f)
        marginal = float(cp.linalg.norm(cp.concatenate((rr - k.a, cc_ - k.b)))) / (1 + float(cp.linalg.norm(cp.concatenate((k.a, k.b)))))
        k.primal_screen31 = max(marginal, float(np.linalg.norm(violations) / (1 + np.linalg.norm(rhs))))
        side.last_root_stats = [dict(iterations=iteration + 1, backtracks=backtracks, projected_residual=float(np.max(np.abs(projected))),
                                     method='coupled scalar projected Newton (fused GPU)')]
        return [cp.asarray(v[j:j + 1]) for j in range(count)]
    side._gsideg_original = side.solve; side.solve = solve; k._gsideg_keep = keep; k._gsideg_cache = cache
    return True


def release(en):
    """Drop the cached G (8 m n bytes on the device) and the closures that hold it, at the Phase-I hand-over."""
    k = getattr(en, 'k', None)
    if k is None or not hasattr(k, '_gsideg_cache'): return
    k._gsideg_cache.clear(); getattr(k, '_gfuse_gt', {}).clear(); k.__dict__.pop('qblock', None); en.side.solve = getattr(en.side, '_gsideg_original', en.side.solve)
