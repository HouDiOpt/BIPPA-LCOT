"""Fused GPU KKT statistics for the generic multi-row bounded route with procedural rows (C1 class; gsideg installed).

generic_stats.observe on the GPU looped over row blocks: it regenerated every side row block by block and formed q,
P, raw and nine dense temporaries per block. Here one kernel per row chunk does the same arithmetic in registers:
q = la + lb + G (gsideg's cached base, original coordinates), P = U expit(q - log U), raw = scale (C + a + b) +
sum_k scale w_k D_k with the side rows D_k generated in registers by gsideg's PCG64 replay / coordinate formulas
(original rows, no centring), and the same sums. FP64; only the summation order differs. The gsideg base cache keeps
one entry (unchanged: one entry, so the device memory seen by the switch gate is the same as before).
"""
import numpy as np

NQ = 9 + 8 + 2      # sums: P, P Cs, U Z, P^2, U^2, min(P,0)^2, max(P-U,0)^2, min(S,0)^2, ps^2+uz^2; side_k (8); min S, max comp
KSRC = r'''
extern "C" __global__ void gkktg(int m,int n,int R_,const int* kind_,const unsigned long long* pcg_,const double* scale_,const unsigned long long* gptr_,const int* gd_,const unsigned long long* T,
 const double* la,const double* lb,const double* G,const double* C,const double* lua,const double* lub,const double* ca,const double* b,
 const double* aa,const double* bb,const double* w,double scale,double* part,double* ccol){
 Rows Q=load(R_,kind_,pcg_,scale_,gptr_,gd_);const int R=Q.R;
 int i=blockIdx.y;int t=threadIdx.x;int j0=(blockIdx.x*blockDim.x+t)*%(CH)d;
 double acc[%(NQ)d];for(int h=0;h<%(NQ)d;h++)acc[h]=0.;acc[17]=1.e300;acc[18]=0.;
 if(j0<n){
  u128 st[RMAX];coeffs(Q,T,i,j0,n,st);u128 M={T[0],T[1]},I={T[2],T[3]};
  double li=la[i],lu=lua[i],ci=ca[i],sa=scale*aa[i];const double* g=G+(long long)i*n;const double* c=C+(long long)i*n;
  int je=j0+%(CH)d<n?j0+%(CH)d:n;
  for(int j=j0;j<je;j++){
   double d[RMAX];
   for(int k=0;k<R;k++){if(Q.kind[k]==0){st[k]=add(mul(M,st[k]),I);d[k]=outd(st[k])*Q.scale[k];}else d[k]=geo(Q,k,i,j);}
   double z=(li+lb[j]+g[j])-(lu+lub[j]),U=ci*b[j];double ez=exp(-fabs(z)),s=1./(1.+ez),P=U*(z>=0?s:ez*s);
   double Cs=scale*c[j];double raw=Cs+sa+scale*bb[j];
   for(int k=0;k<R;k++){raw+=scale*w[k]*d[k];acc[9+k]+=P*d[k];}
   double Z=fmax(-raw,0.),S=raw+Z,ps=P*S,uz=(P-U)*Z;
   acc[0]+=P;acc[1]+=P*Cs;acc[2]+=U*Z;acc[3]+=P*P;acc[4]+=U*U;acc[5]+=fmin(P,0.)*fmin(P,0.);acc[6]+=fmax(P-U,0.)*fmax(P-U,0.);
   acc[7]+=fmin(S,0.)*fmin(S,0.);acc[8]+=ps*ps+uz*uz;acc[17]=fmin(acc[17],S);acc[18]=fmax(acc[18],fmax(fabs(ps),fabs(uz)));
   atomicAdd(ccol+j,P);
  }
 }
 __shared__ double sh[%(NT)d];
 for(int h=0;h<%(NQ)d;h++){sh[t]=acc[h];__syncthreads();
  for(int o=%(NT)d/2;o;o>>=1){if(t<o)sh[t]=h==17?fmin(sh[t],sh[t+o]):h==18?fmax(sh[t],sh[t+o]):sh[t]+sh[t+o];__syncthreads();}
  if(!t)part[((long long)i*gridDim.x+blockIdx.x)*%(NQ)d+h]=sh[0];__syncthreads();}
}
'''
RSRC = r'''
// Bounded marginal roots from a dense base M (rows = output index): x_oj = lout_o - gout_o + lin_j - gin_j + M_oj; find v_o with
// sum_j win_j sigma(x_oj + v_o) = 1/cap (qform.qroots in FP64: same bracket, Newton, bisection every third step, tolerance).
extern "C" __global__ void groot(int rows,int cols,const double* M,const double* lout,const double* gout,const double* lin,const double* gin,
 const double* win,double wsum,double cap,const double* initial,double tol,double* answer,int* failed){
 int o=blockIdx.x,t=threadIdx.x;const double* r=M+(long long)o*cols;double s=lout[o]-gout[o];
 __shared__ double b0[256],b1[256];__shared__ double v_s,lo_s,hi_s;__shared__ int done_s;
 double mx=-1e300,mn=1e300;for(int j=t;j<cols;j+=256){double x=s+lin[j]-gin[j]+r[j];mx=fmax(mx,x);mn=fmin(mn,x);}
 b0[t]=mx;b1[t]=mn;__syncthreads();
 for(int d=128;d;d/=2){if(t<d){b0[t]=fmax(b0[t],b0[t+d]);b1[t]=fmin(b1[t],b1[t+d]);}__syncthreads();}
 if(!t){double ratio=1./(cap*wsum),center=log(ratio)-log1p(-ratio);lo_s=center-b0[0];hi_s=center-b1[0];v_s=fmax(lo_s,fmin(hi_s,initial[o]));done_s=0;}
 __syncthreads();double goal=1./cap;
 for(int it=0;it<180;it++){
  double v=v_s,ms=0.,dr=0.;
  for(int j=t;j<cols;j+=256){double z=s+lin[j]-gin[j]+r[j]+v;double e=exp(-fabs(z)),q=1./(1.+e),p=z>=0?q:e*q;double w=win[j]*p;ms+=w;dr+=w*(1.-p);}
  b0[t]=ms;b1[t]=dr;__syncthreads();
  for(int d=128;d;d/=2){if(t<d){b0[t]+=b0[t+d];b1[t]+=b1[t+d];}__syncthreads();}
  if(!t){double f=b0[0]-goal;
   if(fabs(f)<=tol*goal)done_s=1;
   else{if(f<0)lo_s=v;if(f>0)hi_s=v;double trial=v-f/fmax(b1[0],1e-300);
    v_s=(trial>lo_s&&trial<hi_s&&isfinite(trial)&&it%3!=2)?trial:(lo_s+hi_s)*.5;}}
  __syncthreads();if(done_s)break;
 }
 if(!t){answer[o]=v_s;if(!done_s)atomicMax(failed,1);}
}
'''
_K = None
_R = None


def install(en):
    import cupy as cp, gsideg, generic_stats, simd_p1
    k = en.k
    if not simd_p1.enabled() or not hasattr(k, 'gsideg_ctx'): return []
    ctx = k.gsideg_ctx; G = ctx['G']; D_ = ctx['D']; T = ctx['T']; spec = k.centring
    global _K
    if _K is None:
        pre = gsideg.SRC.split('extern "C" __global__ void geval')[0].replace('#define RMAX 8', '#define RMAX %d' % len(k.rows))
        ks = (KSRC % dict(CH=gsideg.CH, NT=gsideg.NT, NQ=NQ)).replace('const int R=Q.R;', 'const int R=RMAX;')   # compile-time row count
        mod = cp.RawModule(code=pre + ks, options=('--std=c++11',)); _K = mod.get_function('gkktg')
    m, n, R = k.m, k.n, len(k.rows); nb = (n + gsideg.NT * gsideg.CH - 1) // (gsideg.NT * gsideg.CH)
    lua, lub, ca, b = ctx['lua'], ctx['lub'], ctx['ca'], ctx['b']; part = cp.empty((m * nb, NQ))
    orig = generic_stats.observe

    def observe(en_, reference=None):
        if en_ is not en or en_.q.anchor is not None or len(en_.q.sw) != R or k.side_block is not spec['original']: return orig(en_, reference)
        xp = cp; scale = en_.objective_scale
        if hasattr(k, 'root_failed'): assert int(k.root_failed[0]) == 0
        if not hasattr(en_, '_cost_norm23'): en_._cost_norm23 = float(xp.linalg.norm(k.C)) * scale
        g = G(en_.q); col = cp.zeros(n)
        w = cp.asarray(np.array([float(cp.asnumpy(cp.asarray(v)).ravel()[0]) for v in en_.w]))
        _K((nb, m), (gsideg.NT,), (np.int32(m), np.int32(n)) + D_ + (T, cp.ascontiguousarray(en_.q.la), cp.ascontiguousarray(en_.q.lb), g, k.C,
                                    lua, lub, ca, b, cp.ascontiguousarray(en_.a, dtype=cp.float64), cp.ascontiguousarray(en_.b, dtype=cp.float64), w,
                                    np.float64(scale), part, col))
        p = part.reshape(m, nb, NQ); row = p[:, :, 0].sum(1)
        tot = p[:, :, :17].sum(axis=(0, 1)); minimum = p[:, :, 17].min(); compmax = p[:, :, 18].max()
        sums = [tot[1], tot[2], tot[3], tot[4], tot[5], tot[6], tot[7], tot[8]]   # generic_stats order: P C, U Z, P^2, U^2, min(P,0)^2, (P-U)^2+, min(S,0)^2, comp
        side = [tot[9 + j:10 + j] for j in range(R)]; en_._kres = (row, col, side)
        # ---- host tail of generic_stats.observe, unchanged ----
        rm=xp.concatenate((row-k.a,col-k.b));rhs=xp.concatenate((k.a,k.b))
        marginal=xp.linalg.norm(rm)/(1+xp.linalg.norm(rhs));dobj=-scale*(k.a@en_.a+k.b@en_.b)-sums[1]
        side2=xp.asarray(0.);rhs2=xp.asarray(0.);sign2=xp.asarray(0.);comp2=xp.asarray(0.);sideinf=xp.asarray(0.)
        for r,ww_,value in zip(k.rows,en_.w,side):
            ww=scale*ww_;res=value-r.rhs;violation=xp.maximum(res,0) if r.sense=='le' else res
            side2+=xp.sum(violation**2);rhs2+=xp.sum(r.rhs**2);sideinf=xp.maximum(sideinf,xp.abs(violation).max());dobj-=r.rhs@ww
            if r.sense=='le':
                sign2+=xp.sum(xp.minimum(ww,0)**2);comp2+=xp.sum((ww*res)**2);compmax=xp.maximum(compmax,xp.abs(ww*res).max())
        es=xp.sqrt(side2)/(1+xp.sqrt(rhs2));ec=xp.sqrt(sums[5])/(1+xp.sqrt(sums[3]))
        ep=xp.maximum(xp.maximum(marginal,es),xp.maximum(ec,xp.sqrt(sums[4])/(1+xp.sqrt(sums[2]))))
        ed=xp.maximum(xp.sqrt(sums[6]),xp.sqrt(sign2))/(1+en_._cost_norm23)
        po=sums[0];eg=xp.abs(po-dobj)/(1+xp.abs(po)+xp.abs(dobj))
        vals=dict(pobj=po,dobj=dobj,eta_p=ep,eta_d=ed,eta_g=eg,eta_max=xp.maximum(ep,xp.maximum(ed,eg)),eta_marg=marginal,
                  eta_side=es,eta_cap=ec,min_full_reduced_cost=minimum,dual_sign_violation=xp.sqrt(sign2),
                  complementarity_l2=xp.sqrt(sums[7]+comp2),complementarity_max=compmax,
                  primal_marginal_violation_linf=xp.abs(rm).max(),primal_side_violation_linf=sideinf)
        values=k.host(xp.stack([xp.asarray(x).ravel()[0] for x in vals.values()]));assert np.isfinite(values).all()
        result=dict(zip(vals,map(float,values)));en_._dual_bound23=dobj
        result['relative_objective_error']=None if reference is None else abs(result['pobj']-reference)/max(abs(reference),1e-12)
        return result
    generic_stats.observe = observe; generic_stats._kres_patched = True
    done = ['observe_gpu']
    global _R
    if _R is None: _R = cp.RawModule(code=RSRC, options=('--std=c++11',)).get_function('groot')
    a = cp.ascontiguousarray(k.a); cap = float(k.capacity); ga = cp.log(cap * a); gb = cp.log(cap * b); la_ = cp.log(a); lb_ = cp.log(b)
    GT = {}; orig_project = k.project
    def gT(g):          # transient transpose (freed after the call: the device budget of the switch gate is unchanged)
        return cp.ascontiguousarray(g.T)
    import types, time as _t
    def project(self, state, target, axis, initial, deadline):
        if state.anchor is not None or len(state.sw) != R: return orig_project(state, target, axis, initial, deadline)
        if _t.monotonic() >= deadline: raise TimeoutError('Fused generic root deadline')
        g = G(state); la = cp.ascontiguousarray(state.la, dtype=cp.float64); lb = cp.ascontiguousarray(state.lb, dtype=cp.float64)
        if axis == 1: Mx, lout, gout, lin, gin, win = g, la, ga, lb, lb_, b
        else: Mx, lout, gout, lin, gin, win = gT(g), lb, gb, la, la_, a
        out = cp.empty(Mx.shape[0]); failed = cp.zeros(1, dtype=cp.int32)
        _R((Mx.shape[0],), (256,), (np.int32(Mx.shape[0]), np.int32(Mx.shape[1]), Mx, lout, gout, lin, gin, win, np.float64(float(win.sum())),
                                    np.float64(cap), cp.ascontiguousarray(initial, dtype=cp.float64), np.float64(k.root_tol), out, failed))
        del Mx
        if not hasattr(k, 'root_failed'): k.root_failed = cp.zeros(1, dtype=cp.int32)
        cp.maximum(k.root_failed, failed, out=k.root_failed)
        return out
    k.project = types.MethodType(project, k); done.append('project_gpu')
    k._gfuse_gt = GT
    return done
