"""Procedural replay of Cost(kind='uniform_pcg64') coefficients on the GPU (exact FP64, bitwise numpy).

numpy PCG64 (XSL-RR 128/64): s <- M s + I (mod 2^128), output rotr64(hi ^ lo, hi >> 58) of the new state, and
Generator.random() = (out >> 11) * 2^-53. Coefficient (i, j) of a matrix with raw offset o is draw number
t = o + i n + j (0-based) of PCG64(seed), i.e. the output of state s_{t+1} = M^{t+1} s_0 + C_{t+1}.
Jumps use the table (M^(2^b), C_(2^b)), b < 64 (host, exact Python ints); the composition of affine powers commutes.
block(k, s, e): rows s:e of matrix k (one thread per row and 64-column chunk: one jump + 64 steps).
gather(k, Fi, Fj): one jump per entry.
"""
import numpy as np

MASK = (1 << 128) - 1
SRC = r'''
struct u128{unsigned long long hi,lo;};
__device__ __forceinline__ u128 mul(u128 a,u128 b){u128 r;r.lo=a.lo*b.lo;r.hi=__umul64hi(a.lo,b.lo)+a.lo*b.hi+a.hi*b.lo;return r;}
__device__ __forceinline__ u128 add(u128 a,u128 b){u128 r;r.lo=a.lo+b.lo;r.hi=a.hi+b.hi+(r.lo<a.lo);return r;}
__device__ __forceinline__ double outd(u128 s){unsigned long long x=s.hi^s.lo;unsigned rot=(unsigned)(s.hi>>58);
 x=(x>>rot)|(x<<((64-rot)&63));return (double)(x>>11)*(1.0/9007199254740992.0);}
__device__ __forceinline__ u128 jump(u128 s,unsigned long long t,const unsigned long long* T){
 // T: 64 x (Mhi, Mlo, Chi, Clo)
 for(int b=0;t;b++,t>>=1)if(t&1){u128 M={T[4*b],T[4*b+1]},C={T[4*b+2],T[4*b+3]};s=add(mul(M,s),C);}
 return s;}
extern "C" __global__ void block(unsigned long long s0h,unsigned long long s0l,const unsigned long long* T,
 unsigned long long off,long long n,long long r0,long long nr,double* out,double scale){
 const int CH=64;long long nch=(n+CH-1)/CH;long long id=blockIdx.x*(long long)blockDim.x+threadIdx.x;if(id>=nr*nch)return;
 long long r=id/nch,c=(id%nch)*CH;u128 s={s0h,s0l};
 s=jump(s,off+(unsigned long long)((r0+r)*n+c),T);
 u128 M={T[0],T[1]},I={T[2],T[3]};long long e=c+CH<n?c+CH:n;double* o=out+r*n;
 for(long long j=c;j<e;j++){s=add(mul(M,s),I);o[j]=outd(s)*scale;}
}
extern "C" __global__ void gather(unsigned long long s0h,unsigned long long s0l,const unsigned long long* T,
 unsigned long long off,long long n,long long nF,const int* Fi,const int* Fj,double* out,double scale){
 long long e=blockIdx.x*(long long)blockDim.x+threadIdx.x;if(e>=nF)return;u128 s={s0h,s0l};
 s=jump(s,off+(unsigned long long)Fi[e]*n+Fj[e]+1,T);out[e]=outd(s)*scale;
}
'''


def _table(mult, inc):
    rows = []; M, C = mult, inc
    for b in range(64):
        rows.append((M >> 64, M & ((1 << 64) - 1), C >> 64, C & ((1 << 64) - 1)))
        C = (M * C + C) & MASK; M = (M * M) & MASK
    return np.array(rows, dtype=np.uint64).ravel()


class Uniform:
    """Generators for the procedural rows of pb (dict index -> (seed, offset, m, n, scale))."""
    MULT = 0x2360ED051FC65DA44385DF649FCCF645

    def __init__(self, pb, cp):
        from lcot_bench.model import Cost
        self.cp = cp; self.mats = {}
        mod = cp.RawModule(code=SRC, options=('--std=c++11',)); self.kb = mod.get_function('block'); self.kg = mod.get_function('gather')
        for k, r in enumerate(pb.rows):
            if r.kind != 'cost' or r.data['cost']['kind'] != 'uniform_pcg64': continue
            c = Cost(**r.data['cost']); d = c.data
            st = np.random.PCG64(int(d['seed'])).state['state']
            T = cp.asarray(_table(self.MULT, int(st['inc'])))
            s0 = int(st['state'])
            self.mats[k] = dict(s0h=np.uint64(s0 >> 64), s0l=np.uint64(s0 & ((1 << 64) - 1)), T=T, off=np.uint64(int(d.get('offset', 0))),
                                n=int(d['n']), scale=float(d.get('multiplier', 1.)) / c.scale)

    def block(self, k, s, e):
        cp = self.cp; g = self.mats[k]; n = g['n']; nr = e - s; out = cp.empty((nr, n))
        tot = nr * ((n + 63) // 64)
        self.kb(((tot + 127) // 128,), (128,), (g['s0h'], g['s0l'], g['T'], g['off'], np.int64(n), np.int64(s), np.int64(nr), out, g['scale']))
        return out

    def gather(self, k, Fi, Fj):
        cp = self.cp; g = self.mats[k]; nF = int(Fi.size); out = cp.empty(nF)
        if nF:
            self.kg(((nF + 255) // 256,), (256,), (g['s0h'], g['s0l'], g['T'], g['off'], np.int64(g['n']), np.int64(nF),
                                                   cp.ascontiguousarray(Fi, dtype=cp.int32), cp.ascontiguousarray(Fj, dtype=cp.int32), out, g['scale']))
        return out
