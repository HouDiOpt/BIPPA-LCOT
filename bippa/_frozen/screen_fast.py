"""Fast identification kernels shared by engine_cap (classes A, C) and engine_unbounded (class B).

The screening rules use the following kernels:
- witness_dense: the entropic min-<D,P> witness of a scalar 'le' row (levels WIT_LEVELS, WIT_SWEEPS sweeps per
  level, stop at the first level with <D,P> <= rhs, then the WIT largest entries per row) on a dense D, by fused
  kernels: CPU one read of D per sweep (wsweep1, exact first sweep per level), GPU warp-per-row / chunked column
  log-sum-exp kernels and a warp top-K. The frozen code uses numpy/cupy block passes (5-6 passes per half sweep).
- rowtopk / coltopk: K smallest entries per row / column (replace argpartition, which cupy implements by sorting).
- dense_row: one dense copy of a side row (procedural or rank-one rows are generated once instead of per pass).
Results equal the frozen ones up to rounding (log-sum-exp shifts) and tie-breaking among equal values.
"""
import time
import numpy as np

GSRC = r'''
#define NEG_INF __longlong_as_double(0xfff0000000000000ULL)
// f_i = la_i - LSE_j(g_j - D_ij ie): one warp per row, two passes over the row
extern "C" __global__ void wrow(int m,long long n,const double* D,double ie,const double* g,const double* la,double* f){
 int w=(blockIdx.x*blockDim.x+threadIdx.x)>>5,l=threadIdx.x&31;if(w>=m)return;const double* d=D+(long long)w*n;
 double mx=NEG_INF;for(long long j=l;j<n;j+=32){double z=g[j]-d[j]*ie;mx=fmax(mx,z);}
 for(int o=16;o;o>>=1)mx=fmax(mx,__shfl_xor_sync(0xffffffff,mx,o));
 double s=0.;for(long long j=l;j<n;j+=32)s+=exp(g[j]-d[j]*ie-mx);
 for(int o=16;o;o>>=1)s+=__shfl_xor_sync(0xffffffff,s,o);
 if(!l)f[w]=la[w]-mx-log(s);
}
// one-exponential sweep (GPU): row pass stores E_ij = exp(z_ij - mx_i) and w_i = a_i / s_i; the column update is
// g_j <- g_j - log(sum_i w_i E_ij / b_j), the exact identity of the log-domain update at the new f
extern "C" __global__ void wrow2(int m,long long n,const double* D,double ie,const double* g,const double* la,double* f,double* w,double* E){
 int r=(blockIdx.x*blockDim.x+threadIdx.x)>>5,l=threadIdx.x&31;if(r>=m)return;const double* d=D+(long long)r*n;double* er=E+(long long)r*n;
 double mx=NEG_INF;for(long long j=l;j<n;j+=32){double z=g[j]-d[j]*ie;mx=fmax(mx,z);}
 for(int o=16;o;o>>=1)mx=fmax(mx,__shfl_xor_sync(0xffffffff,mx,o));
 double s=0.;for(long long j=l;j<n;j+=32){double e=exp(g[j]-d[j]*ie-mx);er[j]=e;s+=e;}
 for(int o=16;o;o>>=1)s+=__shfl_xor_sync(0xffffffff,s,o);
 if(!l){double ls=log(s);f[r]=la[r]-mx-ls;w[r]=exp(la[r]-ls);}
}
extern "C" __global__ void wcols(int m,long long n,int nch,const double* E,const double* w,double* ps){
 long long j=blockIdx.x*(long long)blockDim.x+threadIdx.x;int c=blockIdx.y;if(j>=n)return;
 int r0=(int)(((long long)c*m)/nch),r1=(int)(((long long)(c+1)*m)/nch);double s=0.;
 for(int i=r0;i<r1;i++)s+=w[i]*E[(long long)i*n+j];ps[(long long)c*n+j]=s;
}
extern "C" __global__ void wcolg(long long n,int nch,const double* ps,const double* lb,double* cs){
 long long j=blockIdx.x*(long long)blockDim.x+threadIdx.x;if(j>=n)return;double s=0.;
 for(int c=0;c<nch;c++)s+=ps[(long long)c*n+j];cs[j]=s*exp(-lb[j]);
}
// partial column LSE over row chunk c: thread per column (coalesced), online max/sum
extern "C" __global__ void wcolp(int m,long long n,int nch,const double* D,double ie,const double* f,double* pm,double* ps){
 long long j=blockIdx.x*(long long)blockDim.x+threadIdx.x;int c=blockIdx.y;if(j>=n)return;
 int r0=(int)(((long long)c*m)/nch),r1=(int)(((long long)(c+1)*m)/nch);double mx=NEG_INF,s=0.;
 for(int i=r0;i<r1;i++){double v=f[i]-D[(long long)i*n+j]*ie;if(v>mx){s=s*exp(mx-v)+1.;mx=v;}else s+=exp(v-mx);}
 pm[(long long)c*n+j]=mx;ps[(long long)c*n+j]=s;
}
extern "C" __global__ void wcolc(long long n,int nch,const double* pm,const double* ps,const double* lb,double* g){
 long long j=blockIdx.x*(long long)blockDim.x+threadIdx.x;if(j>=n)return;double mx=NEG_INF;
 for(int c=0;c<nch;c++)mx=fmax(mx,pm[(long long)c*n+j]);double s=0.;
 for(int c=0;c<nch;c++){double v=pm[(long long)c*n+j];if(v>NEG_INF)s+=ps[(long long)c*n+j]*exp(v-mx);}
 g[j]=lb[j]-mx-log(s);
}
// block partial sums of exp(f_i + g_j - D_ij ie) D_ij (fixed launch: deterministic)
extern "C" __global__ void wval(int m,long long n,const double* D,double ie,const double* f,const double* g,double* part){
 __shared__ double sh[256];int t=threadIdx.x;double v=0.;long long N=(long long)m*n;
 for(long long e=blockIdx.x*256LL+t;e<N;e+=(long long)gridDim.x*256){long long i=e/n,j=e-i*n;double d=D[e];v+=exp(f[i]+g[j]-d*ie)*d;}
 sh[t]=v;__syncthreads();for(int s=128;s;s>>=1){if(t<s)sh[t]+=sh[t+s];__syncthreads();}if(!t)part[blockIdx.x]=sh[0];
}
// K largest (sgn=-1) or smallest (sgn=+1) of X_ij (wit=1: X_ij = -(f_i + g_j - D_ij ie)) per row; warp per row,
// ties to the smaller j; out[i*K+k] = j (or -1 when the row has fewer than K finite values)
template<int KK> __device__ void topk_row(int w,int l,long long n,const double* x,int wit,double fi,const double* g,double ie,
 int K,const unsigned char* mask,int msgn,const double* co,int* out,double* shv,int* shj,double xs){
 double bv[KK];int bj[KK];int c=0;
 for(long long j=l;j<n;j+=32){double v=wit?-(fi+g[j]-x[j]*ie):xs*x[j];
  if(mask){double cv=co[j]*msgn;if(!(cv>0))continue;}
  if(!(v<1e300))continue;
  if(c<K){int p=c++;while(p>0&&(bv[p-1]>v||(bv[p-1]==v&&bj[p-1]>j))){bv[p]=bv[p-1];bj[p]=bj[p-1];p--;}bv[p]=v;bj[p]=(int)j;}
  else if(v<bv[K-1]){int p=K-1;while(p>0&&(bv[p-1]>v||(bv[p-1]==v&&bj[p-1]>j))){bv[p]=bv[p-1];bj[p]=bj[p-1];p--;}bv[p]=v;bj[p]=(int)j;}}
 for(int k=0;k<K;k++){shv[l*K+k]=k<c?bv[k]:1e308*10.;shj[l*K+k]=k<c?bj[k]:0x7fffffff;}
 __syncwarp();
 if(!l){for(int k=0;k<K;k++){int best=-1;double bvv=0.;int bjj=0x7fffffff;
   for(int q=0;q<32*K;q++){double v=shv[q];int j=shj[q];if(j==0x7fffffff)continue;
    if(best<0||v<bvv||(v==bvv&&j<bjj)){best=q;bvv=v;bjj=j;}}
   if(best<0)out[(long long)w*K+k]=-1;else{out[(long long)w*K+k]=bjj;shj[best]=0x7fffffff;}}}
}
extern "C" __global__ void rowtopk(int m,long long n,const double* X,int K,int wit,const double* f,const double* g,double ie,
 const double* co,int msgn,int* out,double xs){
 extern __shared__ unsigned char smem[];int wl=threadIdx.x>>5,l=threadIdx.x&31;int w=blockIdx.x*(blockDim.x>>5)+wl;if(w>=m)return;
 double* shv=(double*)smem+wl*32*K;int* shj=(int*)((double*)smem+(blockDim.x>>5)*32*K)+wl*32*K;
 const double* x=X+(long long)w*n;const double* c=co?co+(long long)w*n:0;
 topk_row<8>(w,l,n,x,wit,wit?f[w]:0.,g,ie,K,co?(const unsigned char*)1:0,msgn,c,out,shv,shj,xs);
}
// K smallest per column over all rows: thread per column, insertion (ties to the smaller i)
extern "C" __global__ void coltopk(int m,long long n,const double* X,double sg,int K,long long* out){
 long long j=blockIdx.x*(long long)blockDim.x+threadIdx.x;if(j>=n)return;double bv[16];int bi[16];int c=0;
 for(int i=0;i<m;i++){double v=sg*X[(long long)i*n+j];
  if(c<K){int p=c++;while(p>0&&bv[p-1]>v){bv[p]=bv[p-1];bi[p]=bi[p-1];p--;}bv[p]=v;bi[p]=i;}
  else if(v<bv[K-1]){int p=K-1;while(p>0&&bv[p-1]>v){bv[p]=bv[p-1];bi[p]=bi[p-1];p--;}bv[p]=v;bi[p]=i;}}
 for(int k=0;k<K;k++)out[(long long)k*n+j]=(long long)bi[k<c?k:0]*n+j;
}
'''
_G = None
NCH = 16
GPU_ONE_EXP = True       # GPU: one exponential per entry (stores E, m x n) when the device holds it
CPU_FIRST_FAST = True    # CPU: also the first sweep of a level by CPU_SWEEP (exact sweep only as the fallback)
CPU_SWEEP = 'wsweep2'    # 'wsweep1': one read of D, two exponentials per entry; 'wsweep2': one exponential per entry


def _gk(cp):
    global _G
    if _G is None:
        mod = cp.RawModule(code=GSRC, options=('--std=c++11',))
        _G = {k: mod.get_function(k) for k in ('wrow', 'wcolp', 'wcolc', 'wval', 'rowtopk', 'coltopk', 'wrow2', 'wcols', 'wcolg')}
    return _G


def _cpu(lib):
    import ctypes
    if not getattr(lib, '_wit_typed', False):
        lib.wsweep1.restype = ctypes.c_int; lib.wsweep2.restype = ctypes.c_int; lib.wvalue.restype = ctypes.c_double; lib._wit_typed = True
    return lib


def witness_dense(xp, D, la, lb, rhs, levels, sweeps, K, lib=None, rec=None):
    """Keys (int64, row-major) of the K largest entries per row of the entropic min-<D,P> witness. D dense C-contiguous
    (numpy with lib = the engine's C++ library, or cupy)."""
    m, n = D.shape
    dmax = float(xp.abs(D).max())
    if dmax == 0: return None
    f = xp.zeros(m); g = xp.zeros(n); lev_used = 0; fallbacks = 0
    if xp is np:
        import ctypes
        L = _cpu(lib); vp = lambda a: ctypes.c_void_p(a.ctypes.data)
        D = np.ascontiguousarray(D); la = np.ascontiguousarray(la); lb = np.ascontiguousarray(lb)
        for lev in levels:
            eps = lev * dmax; lev_used += 1
            for it in range(sweeps):
                if it == 0 and not CPU_FIRST_FAST:
                    L.wsweep(ctypes.c_int(m), ctypes.c_int(n), vp(D), ctypes.c_double(eps), vp(la), vp(lb), vp(f), vp(g))
                else:
                    g0 = g.copy()
                    if getattr(L, CPU_SWEEP)(ctypes.c_int(m), ctypes.c_int(n), vp(D), ctypes.c_double(eps), vp(la), vp(lb), vp(f), vp(g)):
                        g[:] = g0; fallbacks += 1
                        L.wsweep(ctypes.c_int(m), ctypes.c_int(n), vp(D), ctypes.c_double(eps), vp(la), vp(lb), vp(f), vp(g))
            if L.wvalue(ctypes.c_int(m), ctypes.c_int(n), vp(D), ctypes.c_double(eps), vp(f), vp(g)) <= rhs: break
        keys = np.empty(m * K, np.int64)
        L.wtop(ctypes.c_int(m), ctypes.c_int(n), vp(D), ctypes.c_double(eps), vp(f), vp(g), ctypes.c_int(K), vp(keys))
    else:
        cp = xp; G = _gk(cp); D = cp.ascontiguousarray(D); nb = 1024
        pm = cp.empty((NCH, n)); ps = cp.empty((NCH, n)); part = cp.empty(nb)
        E = cp.empty((m, n)) if GPU_ONE_EXP and device_free(cp) > 2 * m * n * 8 else None
        wv = cp.empty(m); cs = cp.empty(n)
        for lev in levels:
            eps = lev * dmax; ie = 1. / eps; lev_used += 1
            for it in range(sweeps):
                if E is not None and it > 0:
                    G['wrow2'](((m * 32 + 255) // 256,), (256,), (np.int32(m), np.int64(n), D, ie, g, la, f, wv, E))
                    G['wcols'](((n + 255) // 256, NCH), (256,), (np.int32(m), np.int64(n), np.int32(NCH), E, wv, ps))
                    G['wcolg'](((n + 255) // 256,), (256,), (np.int64(n), np.int32(NCH), ps, lb, cs))
                    if bool(cp.all((cs > 1e-280) & (cs < 1e280))):
                        g -= cp.log(cs); continue
                    fallbacks += 1
                G['wrow'](((m * 32 + 255) // 256,), (256,), (np.int32(m), np.int64(n), D, ie, g, la, f))
                G['wcolp'](((n + 255) // 256, NCH), (256,), (np.int32(m), np.int64(n), np.int32(NCH), D, ie, f, pm, ps))
                G['wcolc'](((n + 255) // 256,), (256,), (np.int64(n), np.int32(NCH), pm, ps, lb, g))
            G['wval']((nb,), (256,), (np.int32(m), np.int64(n), D, ie, f, g, part))
            if float(part.sum()) <= rhs: break
        del E
        idx = rowtopk(cp, D, K, wit=(f, g, 1. / eps))
        keys = (cp.arange(m, dtype=cp.int64)[:, None] * n + idx.astype(cp.int64)).ravel()
    if rec is not None: rec.update(levels=lev_used, fallbacks=fallbacks, fused=True)
    return keys


def rowtopk(cp, X, K, wit=None, co=None, msgn=1, xs=1., lib=None):
    """Column indices (int32, m x K) of the K smallest xs X_ij per row (wit=(f, g, ie): of -(f_i + g_j - X_ij ie)); with
    co, only entries with msgn co_ij > 0; -1 where a row has fewer than K admissible finite entries. cp = numpy: C++."""
    assert K <= 8
    m, n = X.shape
    if cp is np:
        import ctypes
        X = np.ascontiguousarray(X); out = np.empty((m, K), dtype=np.int32); co = np.ascontiguousarray(co) if co is not None else None
        lib.rowtopk_c(ctypes.c_int(m), ctypes.c_longlong(n), ctypes.c_void_p(X.ctypes.data), ctypes.c_double(xs), ctypes.c_int(K),
                      ctypes.c_void_p(co.ctypes.data if co is not None else 0), ctypes.c_double(msgn), ctypes.c_void_p(out.ctypes.data))
        return out
    G = _gk(cp); out = cp.empty((m, K), dtype=cp.int32); wpb = 8
    f, g, ie = wit if wit is not None else (cp.zeros(1), cp.zeros(1), 0.)
    shm = wpb * 32 * K * (8 + 4)
    G['rowtopk'](((m + wpb - 1) // wpb,), (wpb * 32,), (np.int32(m), np.int64(n), cp.ascontiguousarray(X), np.int32(K),
                 np.int32(wit is not None), f, g, float(ie), cp.ascontiguousarray(co) if co is not None else None, np.int32(msgn), out, float(xs)),
                 shared_mem=shm)
    return out


def coltopk(cp, X, sg, K, lib=None):
    """Keys i*n + j (int64, K x n) of the K smallest sg X_ij per column over all rows. cp = numpy: C++."""
    m, n = X.shape
    if cp is np:
        import ctypes
        X = np.ascontiguousarray(X); out = np.empty((K, n), dtype=np.int64)
        lib.coltopk_c(ctypes.c_int(m), ctypes.c_longlong(n), ctypes.c_void_p(X.ctypes.data), ctypes.c_double(sg), ctypes.c_int(K),
                      ctypes.c_void_p(out.ctypes.data))
        return out
    G = _gk(cp); out = cp.empty((K, n), dtype=cp.int64)
    G['coltopk'](((n + 255) // 256,), (256,), (np.int32(m), np.int64(n), cp.ascontiguousarray(X), float(sg), np.int32(K), out))
    return out


def dense_row(d, r, xp):
    """Dense m x n copy of scalar side row r (one generation pass); the stored array itself when it is dense."""
    u = d.scal[r]; M = u.get('M')
    if M is not None and isinstance(M, xp.ndarray): return M
    m, n = d.m, d.n; out = xp.empty((m, n))
    for s in range(0, m, 512): out[s:s + 512] = d.Db(r, s, min(m, s + 512))
    return out


def device_free(xp):
    """Bytes the device can still allocate (pool limit and physical memory); CPU: MemAvailable."""
    if xp is np:
        try: return int([l for l in open('/proc/meminfo') if l.startswith('MemAvailable')][0].split()[1]) * 1024
        except Exception: return 0
    pool = xp.get_default_memory_pool(); lim = pool.get_limit() or xp.cuda.Device().mem_info[1]
    return int(min(lim - pool.used_bytes(), xp.cuda.Device().mem_info[0] + pool.free_bytes()))


PRICE_ADAPT = True   # adaptive dense pricing: after a pricing that adds nothing the gap to the next one doubles (1, 2, 4, ...
PRICE_MAX = 4        # ... at most PRICE_MAX steps); any addition resets it to 1. Steps between pricings keep the F-only shrink.
                     # The dense FP64 certificate before stopping is unchanged (a failed certificate prices as before).


class PriceSchedule:
    """When the dense pricing pass runs (engine run loops)."""
    def __init__(self):
        self.next = 0; self.gap = 1; self.skipped = 0; self.priced = 0

    def due(self, it):
        if not PRICE_ADAPT or it >= self.next: return True
        self.skipped += 1; return False

    def done(self, it, added):
        self.priced += 1; self.gap = 1 if added else min(2 * self.gap, PRICE_MAX); self.next = it + self.gap


def index_arrays(xp, Fi, Fj, m, n, lib=None):
    """rptr (row pointers of row-sorted F), perm (stable column order) and cptr: CPU by one counting pass (C++),
    GPU as before (searchsorted + stable argsort). Values equal the frozen ones."""
    if xp is np and lib is not None:
        import ctypes
        nF = int(Fi.size); Fi = np.ascontiguousarray(Fi, dtype=np.int32); Fj = np.ascontiguousarray(Fj, dtype=np.int32)
        rptr = np.empty(m + 1, np.int64); perm = np.empty(nF, np.int32); cptr = np.empty(n + 1, np.int64)
        lib.rptr_c(ctypes.c_longlong(nF), ctypes.c_int(m), ctypes.c_void_p(Fi.ctypes.data), ctypes.c_void_p(rptr.ctypes.data))
        lib.csort(ctypes.c_longlong(nF), ctypes.c_int(n), ctypes.c_void_p(Fj.ctypes.data), ctypes.c_void_p(perm.ctypes.data), ctypes.c_void_p(cptr.ctypes.data))
        return rptr, perm, cptr
    rptr = xp.searchsorted(Fi, xp.arange(m + 1, dtype=xp.int32)).astype(xp.int64)
    perm = xp.argsort(Fj, kind='stable').astype(xp.int32)
    cptr = xp.searchsorted(Fj[perm], xp.arange(n + 1, dtype=xp.int32)).astype(xp.int64)
    return rptr, perm, cptr
