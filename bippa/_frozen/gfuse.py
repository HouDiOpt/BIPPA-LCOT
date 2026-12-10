"""Fused GPU kernels for the early steps of the bounded vector route (no anchor, at most one row-wise side row):
the KKT statistics of cheap.observe, the plan sums of Kernel.stats and generic_side.rowwise_project, each one
launch over all rows with the mirror coordinate formed in registers (theta = la_i + lb_j - T C_ij + sw_i V_j -
log U_ij, log U from per-row/per-column logarithms) instead of a 128/512-row block loop that materialises q in
global memory. FP64 throughout, same formulas; only the summation order and log U rounding differ.
LCOT_SIMD=0 disables it (paired baseline)."""
import os
import types
import numpy as np


def _slack_p1():
    """Slack kernel in Phase I (always on in this package; see slack_rule.SLACK_P1)."""
    import slack_rule
    return slack_rule.enabled()

SRC = r'''
#include <math_constants.h>
#define INFINITY CUDART_INF
__device__ __forceinline__ double sigd(double x){double e=exp(-fabs(x));double s=1./(1.+e);return x>=0.?s:e*s;}
extern "C" __global__ void kktv(int m,int n,const double* la,const double* lb,const double* sw,const double* V,double T,
 const double* C,const double* lua,const double* lgb,const double* ua,const double* b,const double* aa,const double* bb,
 const double* w,double scale,int side,double* col,double* out){
 int i=blockIdx.x,t=threadIdx.x;
 double v[12]={0,0,0,0,0,0,0,0,1.e300,0,0,0};
 double li=la[i]-lua[i],si=side?sw[i]:0.,wi=side?w[i]:0.,ai=aa[i],ui=ua[i];
 for(int j=t;j<n;j+=256){
  double mm=side?V[j]:0.,c=C[(long)i*n+j];
  double x=li+lb[j]+si*mm-T*c-lgb[j];double U=ui*b[j],P=U*sigd(x);
  double raw=scale*(c+ai+bb[j]+wi*mm);double Z=fmax(-raw,0.),S=raw+Z,ps=P*S,uz=(P-U)*Z;
  v[0]+=P;v[1]+=scale*P*c;v[2]+=U*Z;v[3]+=ps*ps+uz*uz;v[4]+=P*P;
  v[5]+=fmin(P,0.)*fmin(P,0.);v[6]+=fmax(P-U,0.)*fmax(P-U,0.);v[8]=0.;
  v[9]=fmax(v[9],fmax(fabs(ps),fabs(uz)));v[10]+=P*mm;v[11]=fmax(v[11],fmax(-raw,0.));atomicAdd(col+j,P);
 }
 __shared__ double s[12][256];
 for(int h=0;h<12;h++)s[h][t]=v[h];__syncthreads();
 for(int d=128;d;d/=2){if(t<d)for(int h=0;h<12;h++){
  if(h==8)s[h][t]=fmin(s[h][t],s[h][t+d]);
  else if(h==9||h==11)s[h][t]=fmax(s[h][t],s[h][t+d]);
  else s[h][t]+=s[h][t+d];}__syncthreads();}
 if(!t)for(int h=0;h<12;h++)out[(long)i*12+h]=s[h][0];
}
extern "C" __global__ void sumv(int m,int n,const double* la,const double* lb,const double* sw,const double* V,double T,
 const double* C,const double* lua,const double* lgb,const double* ua,const double* b,int side,double* row,double* col,double* sd){
 int i=blockIdx.x,t=threadIdx.x;double r=0.,q=0.;double li=la[i]-lua[i],si=side?sw[i]:0.,ui=ua[i];
 for(int j=t;j<n;j+=256){double mm=side?V[j]:0.;double x=li+lb[j]+si*mm-T*C[(long)i*n+j]-lgb[j];double P=ui*b[j]*sigd(x);
  r+=P;q+=P*mm;atomicAdd(col+j,P);}
 __shared__ double s[2][256];s[0][t]=r;s[1][t]=q;__syncthreads();
 for(int d=128;d;d/=2){if(t<d){s[0][t]+=s[0][t+d];s[1][t]+=s[1][t+d];}__syncthreads();}
 if(!t){row[i]=s[0][0];if(side)sd[i]=s[1][0];}
}
// generic_side.rowwise_project, one block per row (same Newton / bracket / fallback; 160 iterations at most).
extern "C" __global__ void rwprojv(int m,int n,const double* la,const double* lb,const double* sw,const double* g,double T,
 const double* C,const double* lua,const double* lgb,const double* ua,const double* b,const double* a,const double* rhs,int le,
 const double* x0,double* x,double* rr,double* col,double* sv,int* bad){
 int i=blockIdx.x,t=threadIdx.x;const double* c=C+(long)i*n;double li=la[i]-lua[i],si=sw[i],ui=ua[i];
 __shared__ double s[2][256];__shared__ double xi_s,lo_s,hi_s;__shared__ int done_s,inact_s;
 if(le){double f0=0.;for(int j=t;j<n;j+=256){double z=li+lb[j]+si*g[j]-T*c[j]-lgb[j];f0+=ui*b[j]*sigd(z)*g[j];}
  s[0][t]=f0;__syncthreads();for(int d=128;d;d/=2){if(t<d)s[0][t]+=s[0][t+d];__syncthreads();}
  if(!t){double f=s[0][0]-rhs[i];inact_s=f<=0.;lo_s=0.;hi_s=INFINITY;xi_s=inact_s?0.:fmax(x0[i],0.);}}
 else if(!t){inact_s=0;lo_s=-INFINITY;hi_s=INFINITY;xi_s=x0[i];}
 __syncthreads();
 double f=0.;
 for(int it=0;it<160;it++){
  double xi=xi_s,ff=0.,der=0.;
  for(int j=t;j<n;j+=256){double gj=g[j];double z=li+lb[j]+si*gj-T*c[j]-lgb[j];double p=sigd(z-xi*gj);double P=ui*b[j]*p;ff+=P*gj;der-=P*(1.-p)*gj*gj;}
  s[0][t]=ff;s[1][t]=der;__syncthreads();
  for(int d=128;d;d/=2){if(t<d){s[0][t]+=s[0][t+d];s[1][t]+=s[1][t+d];}__syncthreads();}
  if(!t){f=s[0][0]-rhs[i];double dd=s[1][0];int done=fabs(f)<=1e-11*a[i]||inact_s;done_s=done;
   if(!done){double lo=lo_s,hi=hi_s;if(f>0)lo=xi;if(f<0)hi=xi;
    double trial=xi-f/fmin(dd,-1e-300);int safe=isfinite(trial)&&trial>lo&&trial<hi;
    double fb=(isfinite(lo)&&isfinite(hi))?(lo+hi)/2:xi+(f>0?1.:-1.)*fmax(1.,fabs(xi));if(le)fb=fmax(fb,0.);
    xi_s=safe?trial:fb;lo_s=lo;hi_s=hi;}
   sv[i]=le?fmax(f,0.):f;}
  __syncthreads();if(done_s)break;
 }
 if(!t&&!done_s)atomicAdd(bad,1);
 double xi=xi_s,r=0.;
 for(int j=t;j<n;j+=256){double gj=g[j];double z=li+lb[j]+si*gj-T*c[j]-lgb[j];double P=ui*b[j]*sigd(z-xi*gj);r+=P;atomicAdd(col+j,P);}
 s[0][t]=r;__syncthreads();for(int d=128;d;d/=2){if(t<d)s[0][t]+=s[0][t+d];__syncthreads();}
 if(!t){rr[i]=s[0][0];x[i]=xi;}
}
extern "C" __global__ void planv(long long mn,int n,const double* la,const double* lb,const double* sw,const double* V,double T,
 const double* C,const double* lua,const double* lgb,const double* ua,const double* b,int side,double* P){
 long long e=blockIdx.x*(long long)blockDim.x+threadIdx.x;if(e>=mn)return;int i=(int)(e/n),j=(int)(e-(long long)i*n);
 double x=la[i]-lua[i]+lb[j]+(side?sw[i]*V[j]:0.)-T*C[e]-lgb[j];P[e]=ua[i]*b[j]*sigd(x);
}
'''
_K = None


def _kern():
    global _K
    if _K is None:
        import cupy as cp
        mod = cp.RawModule(code=SRC, options=('--std=c++11',)); _K = {k: mod.get_function(k) for k in ('kktv', 'sumv', 'rwprojv', 'planv')}
        if _slack_p1():
            _allow_slack_dispatch()
    return _K


SLACK_SRC = r'''
extern "C" __global__ void rwprojv_slack(int n, const double* la, const double* lb,
 const double* sw, const double* g, double T, const double* C, const double* lua,
 const double* lgb, const double* ua, const double* b, const double* a, const double* rhs,
 const double* log_s, const double* gamma, double* x, double* rr, double* col,
 double* sv, double* abs_f, int* iters, int* bad){
 const int i = blockIdx.x, t = threadIdx.x;
 const double* c = C + (long long)i*n;
 const double li = la[i] - lua[i], si = sw[i], ui = ua[i];
 const double gi = gamma[i], ls = log_s[i], rhs_i = rhs[i], tol = 1e-11*a[i];
 __shared__ double s[2][256], xi_shared;
 __shared__ int converged;
 if(!t) xi_shared = 0.;
 __syncthreads();

 double lo = -INFINITY, hi = INFINITY;
 for(int it = 1; it <= 160; it++){
  const double xi = xi_shared;
  if(!isfinite(xi)){
   if(!t) atomicMin(bad, i);
   return;
  }
  double ff = 0., der = 0.;
  for(int j = t; j < n; j += 256){
   const double gj = g[j], z = li + lb[j] + si*gj - T*c[j] - lgb[j];
   const double p = sigd(z - xi*gj), P = ui*b[j]*p;
   ff += P*gj;
   der -= P*(1. - p)*gj*gj;
  }
  s[0][t] = ff;
  s[1][t] = der;
  __syncthreads();
  for(int d = 128; d; d /= 2){
   if(t < d){ s[0][t] += s[0][t+d]; s[1][t] += s[1][t+d]; }
   __syncthreads();
  }
  if(!t){
   // Evaluate RowSlack.value and RowSlack.deriv using the device mirror arrays.
   const double slack = exp(ls - xi/gi), plan_f = s[0][0] - rhs_i;
   const double f = plan_f + slack;
   converged = fabs(f) <= tol;
   if(converged){
    sv[i] = fmax(plan_f, 0.);
    abs_f[i] = fabs(f);
    iters[i] = it;
   } else {
    if(f > 0.) lo = xi;
    if(f < 0.) hi = xi;
    const double xs = (f > 0. && plan_f < 0.) ? gi*(ls - log(-plan_f)) : lo;
    if(xs > lo && xs < hi){
     xi_shared = xs;  // The next evaluation sets the bracket from its sign.
    } else {
     const double dd = s[1][0] - slack/gi;
     const double trial = xi - f/fmin(dd, -1e-300);
     const bool safe = isfinite(trial) && trial > lo && trial < hi;
     const double fallback = (isfinite(lo) && isfinite(hi)) ? (lo + hi)/2 :
                             xi + (f > 0. ? 1. : -1.)*fmax(1., fabs(xi));
     xi_shared = safe ? trial : fallback;
    }
   }
  }
  __syncthreads();
  if(converged) break;
 }
 if(!converged){
  if(!t) atomicMin(bad, i);
  return;
 }

 const double xi = xi_shared;
 double mass = 0.;
 for(int j = t; j < n; j += 256){
  const double gj = g[j], z = li + lb[j] + si*gj - T*c[j] - lgb[j];
  const double P = ui*b[j]*sigd(z - xi*gj);
  mass += P;
  atomicAdd(col+j, P);
 }
 s[0][t] = mass;
 __syncthreads();
 for(int d = 128; d; d /= 2){
  if(t < d) s[0][t] += s[0][t+d];
  __syncthreads();
 }
 if(!t){ rr[i] = s[0][0]; x[i] = xi; }
}
'''
_SLACK_KERNEL = None


def _slack_kern(cp):
    global _SLACK_KERNEL
    if _SLACK_KERNEL is None:
        prelude = SRC.split('extern "C"', 1)[0]
        mod = cp.RawModule(code=prelude + SLACK_SRC, options=('--std=c++11',))
        _SLACK_KERNEL = mod.get_function('rwprojv_slack')
    return _SLACK_KERNEL


def applies(en, route):
    k = en.k
    if not k.gpu or route != 'vector' or not k.finite or getattr(k, 'generic_side34', False) or getattr(k, 'dense_u', False): return False
    rows = k.rows
    if len(rows) > 1: return False
    if rows and not (rows[0].kind == 'rowwise' and rows[0].data['V'].shape[1] == 1 and bool((rows[0].data['X'] == 0).all())): return False
    return True


def _allow_slack_dispatch():
    # run_cap prewarms _kern before simd_p1.install, whose CPU overlay
    # rejects GPU slack. Dispatch only the supported GPU inequality route here.
    import simd_p1

    original_install = simd_p1.install

    def install_q3(en, route):
        if (_slack_p1() and simd_p1.enabled()
                and applies(en, route) and en.k.rows and en.k.rows[0].sense == 'le'):
            parts = install(en, route)
            simd_p1.INFO['installed'] = parts
            return parts
        return original_install(en, route)

    simd_p1.install = install_q3


def install(en, route):
    import simd_p1
    if not simd_p1.enabled(): return []
    if getattr(en.k, 'generic_side34', False) and hasattr(en.k, 'gsideg_ctx'):
        import gfuse_g; return gfuse_g.install(en)
    if not applies(en, route): return []
    import cupy as cp
    K = _kern(); k = en.k; m, n = k.m, k.n; cap = float(k.capacity); nrows = len(k.rows); done = []
    C = cp.ascontiguousarray(k.C)
    b = cp.ascontiguousarray(k.b); a = cp.ascontiguousarray(k.a); ua = cap * a; lua = cp.log(ua); lgb = cp.log(b)
    z1 = cp.zeros(1); i32 = np.int32; f64 = np.float64
    def V(): return cp.ascontiguousarray(k.rows[0].data['V'][:, 0]) if nrows else z1
    def usable(st): return st.anchor is None and len(st.sw) == nrows
    def c64(x): return cp.ascontiguousarray(x, dtype=cp.float64)

    orig_stats = k.stats
    def stats(self, state, moments=False):
        if moments or not usable(state): return orig_stats(state, moments)
        row = cp.empty(m); col = cp.zeros(n); sd = cp.empty(m) if nrows else z1
        K['sumv']((m,), (256,), (i32(m), i32(n), c64(state.la), c64(state.lb), c64(state.sw[0]) if nrows else z1, V(), f64(state.T), C,
                                 lua, lgb, ua, b, i32(1 if nrows else 0), row, col, sd))
        return row, col, ([sd] if nrows else []), cp.zeros(n), cp.zeros(())
    k.stats = types.MethodType(stats, k); done.append('stats')

    import cheap, balance_stats
    orig_obs = cheap.observe
    def observe(en_, reference=None):
        if en_ is not en or not usable(en_.q) or not getattr(en_, 'vector_state', True): return orig_obs(en_, reference)
        scale = en_.objective_scale
        if hasattr(k, 'root_failed'): assert int(k.root_failed[0]) == 0, 'Device bounded root failed'
        if not hasattr(en_, '_kkt23'):
            en_._kkt23 = (cp.empty((m, 12)), cp.zeros(n), cp.zeros(1)); en_._cost_norm23 = float(cp.linalg.norm(k.C)) * scale
        st, col, zero = en_._kkt23; col.fill(0)
        side = 2 if nrows else 0; w = c64(en_.w[0]) if nrows else z1
        K['kktv']((m,), (256,), (i32(m), i32(n), c64(en_.q.la), c64(en_.q.lb), c64(en_.q.sw[0]) if nrows else z1, V(), f64(en_.q.T), C,
                                 lua, lgb, ua, b, c64(en_.a), c64(en_.b), w, f64(scale), i32(side), col, st))
        stats_ = st
        # ---- host tail of cheap.observe, unchanged ----
        rm=cp.concatenate((stats_[:,0]-k.a,col-k.b));rhs=cp.concatenate((k.a,k.b))
        em=cp.linalg.norm(rm)/(1+cp.linalg.norm(rhs))
        sums=stats_.sum(0);dobj=-scale*(k.a@en_.a+k.b@en_.b)-sums[2]
        side2=rhs2=sign2=comp2=0.;sideinf=compmax=0.
        if side:
            row=en_.side.rows[0];ww=scale*w
            res=stats_[:,10]-row.rhs
            violation=cp.maximum(res,0) if row.sense=='le' else res
            side2=cp.sum(violation**2);rhs2=cp.sum(row.rhs**2)
            sideinf=cp.max(cp.abs(violation));dobj-=row.rhs@ww
            if row.sense=='le':
                sign2=cp.sum(cp.minimum(ww,0)**2);comp2=cp.sum((ww*res)**2)
                compmax=cp.max(cp.abs(ww*res))
        es=cp.sqrt(side2)/(1+cp.sqrt(rhs2))
        capnorm=(k.capacity*cp.linalg.norm(k.a)*cp.linalg.norm(k.b)) if k.finite else 0.
        ec=cp.sqrt(sums[6])/(1+capnorm)
        ep=cp.maximum(cp.maximum(em,es),cp.maximum(ec,cp.sqrt(sums[5])/(1+cp.sqrt(sums[4]))))
        ed=cp.maximum(cp.sqrt(sums[7]),cp.sqrt(sign2))/(1+en_._cost_norm23)
        po=sums[1];eg=cp.abs(po-dobj)/(1+cp.abs(po)+cp.abs(dobj))
        values=dict(pobj=po,dobj=dobj,eta_p=ep,eta_d=ed,eta_g=eg,
            eta_max=cp.maximum(ep,cp.maximum(ed,eg)),eta_marg=em,eta_cap=ec,eta_side=es,
            min_full_reduced_cost=stats_[:,8].min(),dual_sign_violation=cp.sqrt(sign2),
            complementarity_l2=cp.sqrt(sums[3]+comp2),complementarity_max=cp.maximum(stats_[:,9].max(),compmax),
            primal_marginal_violation_linf=cp.abs(rm).max(),primal_side_violation_linf=cp.asarray(sideinf))
        numbers=k.host(cp.stack([cp.asarray(v_) for v_ in values.values()]))
        result=dict(zip(values,map(float,numbers)))
        result['relative_objective_error']=None if reference is None else abs(result['pobj']-reference)/max(abs(reference),1e-12)
        en_._dual_bound23=dobj
        return result
    cheap.observe = observe; balance_stats.partial = observe; done.append('observe')

    def plan(state):
        if not usable(state): return None
        P = cp.empty((m, n)); mn = m * n
        K['planv'](((mn + 255) // 256,), (256,), (np.int64(mn), i32(n), c64(state.la), c64(state.lb), c64(state.sw[0]) if nrows else z1, V(),
                                                  f64(state.T), C, lua, lgb, ua, b, i32(1 if nrows else 0), P))
        return P
    k.gfuse_plan = plan; done.append('plan')

    if nrows and k.rows[0].sense in ('eq', 'le'):
        import generic_side
        orig_rw = generic_side.rowwise_project
        def rowwise_project(side, base, w, deadline):
            row = side.rows[0]
            if side.k is not k or not usable(base) or row.sense not in ('eq', 'le'): return orig_rw(side, base, w, deadline)
            x = cp.empty(m); rr = cp.empty(m); cc = cp.zeros(n); sv = cp.empty(m); bad = cp.zeros(1, dtype=cp.int32)
            K['rwprojv']((m,), (256,), (i32(m), i32(n), c64(base.la), c64(base.lb), c64(base.sw[0]), V(), f64(base.T), C, lua, lgb, ua, b, a,
                                        c64(row.rhs), i32(1 if row.sense == 'le' else 0), c64(w[0]), x, rr, cc, sv, bad))
            if int(bad[0]): raise RuntimeError('General bounded rowwise side root failed')
            k.primal_screen31 = max(float(cp.linalg.norm(cp.concatenate((rr - k.a, cc - k.b))) / (1 + cp.linalg.norm(cp.concatenate((k.a, k.b))))),
                                    float(cp.linalg.norm(sv) / (1 + cp.linalg.norm(row.rhs))))
            side.last_root_stats = [dict(fused_gpu=True)]
            return [x]
        generic_side.rowwise_project = rowwise_project; done.append('rowwise_project')
        if k.rows[0].sense == 'le' and _slack_p1():
            import slack_rule
            import time

            if slack_rule.enabled():
                root = _slack_kern(cp)
                row_slack = None

                def slack_rowwise_project(side, base, w, deadline):
                    nonlocal row_slack
                    if side.k is not k or not usable(base) or side.rows[0].sense != 'le':
                        return rowwise_project(side, base, w, deadline)
                    if time.monotonic() >= deadline:
                        raise TimeoutError('General bounded rowwise side deadline')

                    g = V()
                    rhs = c64(side.rows[0].rhs)
                    common = (i32(n), c64(base.la), c64(base.lb), c64(base.sw[0]), g,
                              f64(base.T), C, lua, lgb, ua, b)
                    x, rr, cc, sv = cp.empty(m), cp.empty(m), cp.zeros(n), cp.empty(m)
                    if row_slack is None:
                        # C is the normalized coefficient of T. Centred g is
                        # the coefficient of x. Both norms are in plan-exponent units.
                        g_min = float(g.min())
                        cost_norm = max(float(C.max()), -float(C.min()))
                        row_norm = max(float(g.max()), -g_min)
                        if not (0. < cost_norm < np.inf and 0. < row_norm < np.inf):
                            raise ValueError('GPU row slack requires positive finite cost and row norms')
                        gamma = cost_norm / row_norm
                        if not 0. < slack_rule.GAMMA_FACTOR * gamma < np.inf:
                            raise ValueError('GPU row slack requires positive finite gamma')
                        bound = slack_rule.scale_v(cp, rhs, a * g_min)
                        K['sumv']((m,), (256,), (i32(m),) + common + (i32(1), rr, cc, sv))
                        row_slack = slack_rule.RowSlack(cp, rhs, sv, bound, gamma)
                        # Keep the first-base mirror across start_rule trials,
                        # matching the CPU simd_p1 closure lifetime.
                        slack_rule.register('gfuse', row_slack)
                        cc.fill(0)

                    abs_f, its = cp.empty(m), cp.empty(m, dtype=cp.int32)
                    bad = cp.full(1, m, dtype=cp.int32)
                    root((m,), (256,), common + (
                        a, rhs, row_slack.log_s, row_slack.gamma, x, rr, cc, sv, abs_f, its, bad))
                    bad_row = int(bad[0])
                    if bad_row != m:
                        raise RuntimeError(f'General bounded rowwise slack root failed at row {bad_row}')
                    if time.monotonic() >= deadline:
                        raise TimeoutError('General bounded rowwise side deadline')

                    k.primal_screen31 = max(
                        float(cp.linalg.norm(cp.concatenate((rr - k.a, cc - k.b))) /
                              (1 + cp.linalg.norm(cp.concatenate((k.a, k.b))))),
                        float(cp.linalg.norm(sv) / (1 + cp.linalg.norm(rhs))))
                    iterations = int(its.max())
                    side.last_root_stats = [dict(iterations=iterations, rows=m, inactive=0, fused_gpu=True)]
                    row_slack.commit(x, abs_f, iterations)
                    return [x]

                generic_side.rowwise_project = slack_rowwise_project
    return done


# ---- dup.certificate / dup.Reduced.expand on the GPU (aggregated unbounded instances, B3 class) ----
DSRC = r'''
#define RMAX 8
extern "C" __global__ void dcertg(int m,int n,int R,int hasC,const double* P,const double* C,const double* cf,const double* cg,
 const unsigned long long* Mp,const unsigned long long* fp,const unsigned long long* gp,int hasG,const double* V,const double* X,
 const double* A,const double* B,const double* XR,const double* W,double* out){
 int i=blockIdx.x,t=threadIdx.x;const double* p=P+(long long)i*n;double acc[3+RMAX];for(int h=0;h<3+RMAX;h++)acc[h]=0.;
 double ai=A[i],xr=hasG?XR[i]:0.,xi=hasG?X[i]:0.,fi=hasC?0.:cf[i];
 for(int j=t;j<n;j+=256){double pj=p[j];double cv=hasC?C[(long long)i*n+j]:fi*cg[j];double S=(cv+ai)+B[j];
  if(hasG){double G=V[j]-xi;S=S+xr*G;acc[2]+=G*pj;}
  acc[0]+=cv*pj;
  for(int r=0;r<R;r++){double d=Mp[r]?((const double*)Mp[r])[(long long)i*n+j]:((const double*)fp[r])[i]*((const double*)gp[r])[j];
   S=S+W[r]*d;acc[3+r]+=d*pj;}
  double s=S<0.?S:0.;acc[1]+=s*s;}
 __shared__ double sh[256];
 for(int h=0;h<3+R;h++){sh[t]=acc[h];__syncthreads();for(int o=128;o;o>>=1){if(t<o)sh[t]+=sh[t+o];__syncthreads();}
  if(!t)out[(long long)i*(3+RMAX)+h]=sh[0];__syncthreads();}
}
extern "C" __global__ void dexpandg(long long mn,int n,int K,const double* Pred,const long long* rc,const long long* cc,const double* fa,
 const double* fb,double* out){
 long long e=blockIdx.x*(long long)blockDim.x+threadIdx.x;if(e>=mn)return;int i=(int)(e/n),j=(int)(e-(long long)i*n);
 out[e]=Pred[rc[i]*(long long)K+cc[j]]*fa[i]*fb[j];
}
'''
_DK = None


def _dk():
    global _DK
    if _DK is None:
        import cupy as cp
        mod = cp.RawModule(code=DSRC, options=('--std=c++11',)); _DK = {k: mod.get_function(k) for k in ('dcertg', 'dexpandg')}
    return _DK


def dexpand_gpu(Pred, rcls, ccls, fa, fb):
    import cupy as cp
    K = _dk(); Pred = cp.ascontiguousarray(cp.asarray(Pred), dtype=cp.float64); m, n = len(rcls), len(ccls); out = cp.empty((m, n)); mn = m * n
    K['dexpandg'](((mn + 255) // 256,), (256,), (np.int64(mn), np.int32(n), np.int32(Pred.shape[1]), Pred, cp.asarray(rcls, dtype=cp.int64),
                                                 cp.asarray(ccls, dtype=cp.int64), cp.ascontiguousarray(fa, dtype=cp.float64),
                                                 cp.ascontiguousarray(fb, dtype=cp.float64), out))
    return out


def dcert_gpu(d, P, A, B, XR, W):
    import cupy as cp
    m, n, R = d.m, d.n, d.R
    if R > 8 or not (isinstance(P, cp.ndarray) and P.flags.c_contiguous and P.dtype == cp.float64): return None
    K = _dk(); z = cp.zeros(1); keep = []
    def ptr(x): x = cp.ascontiguousarray(x, dtype=cp.float64); keep.append(x); return x.data.ptr
    C = cp.ascontiguousarray(d.C) if d.Cf is None else None
    cf, cg = (z, z) if d.Cf is None else (cp.ascontiguousarray(d.Cf[0]), cp.ascontiguousarray(d.Cf[1]))
    Mp = cp.asarray(np.array([ptr(u['M']) if 'M' in u else 0 for u in d.scal] or [0], dtype=np.uint64))
    fp = cp.asarray(np.array([ptr(u['f'][0]) if 'f' in u else 0 for u in d.scal] or [0], dtype=np.uint64))
    gp = cp.asarray(np.array([ptr(u['f'][1]) if 'f' in u else 0 for u in d.scal] or [0], dtype=np.uint64))
    rw = d.rw; V = cp.ascontiguousarray(rw['V'], dtype=cp.float64).ravel() if rw is not None else z
    X = cp.ascontiguousarray(rw['X'], dtype=cp.float64).ravel() if rw is not None else z
    out = cp.empty((m, 11))
    K['dcertg']((m,), (256,), (np.int32(m), np.int32(n), np.int32(R), np.int32(C is not None), P, C if C is not None else z, cf, cg, Mp, fp, gp, np.int32(rw is not None),
                               V, X, cp.ascontiguousarray(A, dtype=cp.float64), cp.ascontiguousarray(B, dtype=cp.float64),
                               cp.ascontiguousarray(XR, dtype=cp.float64), cp.asarray(np.ascontiguousarray(W, dtype=float)), out))
    tot = cp.asnumpy(out.sum(0))
    return float(tot[0]), tot[3:3 + R].copy(), (out[:, 2].copy() if rw is not None else None), float(tot[1])
