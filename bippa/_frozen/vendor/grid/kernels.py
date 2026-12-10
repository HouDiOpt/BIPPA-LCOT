"""Exact, untruncated FP64 separable log contractions for C-order square grids.

Two coordinate passes use O(L^3) arithmetic and O(L^2) storage. The linear plus
quadratic distance transform uses online monotone upper hulls, O(L) per line.
This module has no import-time benchmark.
"""
import numpy as np
from numba import njit

@njit(cache=True)
def _half_max(h, a, b):
    n=len(h); out=np.full(n,-np.inf)
    if b == 0:
        best=-np.inf
        for p in range(n):
            best=max(best,h[p]+a*p);out[p]=best-a*p
        return out
    slopes=np.empty(n); intercepts=np.empty(n); starts=np.empty(n)
    tail=0;head=0
    for p in range(n):
        if np.isfinite(h[p]):
            m=2*b*p;c=h[p]-b*p*p+a*p;z=-np.inf
            while tail>head:
                z=(intercepts[tail-1]-c)/(m-slopes[tail-1])
                if z>starts[tail-1]:break
                tail-=1
            if tail==head:z=-np.inf
            slopes[tail]=m;intercepts[tail]=c;starts[tail]=z;tail+=1
        while head+1<tail and starts[head+1]<=p:head+=1
        if head<tail:out[p]=slopes[head]*p+intercepts[head]-b*p*p-a*p
    return out

@njit(cache=True)
def distance_max(h,a,b):
    if a<0 or b<0:
        out=np.empty(len(h))
        for p in range(len(h)):
            best=-np.inf
            for q in range(len(h)):best=max(best,h[q]-a*abs(p-q)-b*(p-q)**2)
            out[p]=best
        return out
    left=_half_max(h,a,b);right=_half_max(h[::-1],a,b)[::-1]
    return np.maximum(left,right)

@njit(cache=True)
def _stage(H,E1,E2,E22,M,V,pen,D1,D2,a,b,g1,g2,mode):
    L=H.shape[0];out=np.empty_like(H);o1=np.zeros_like(H);o2=np.zeros_like(H)
    o22=np.zeros_like(H);om=np.zeros_like(H);ov=np.zeros_like(H)
    for x in range(L):
        maxima=distance_max(H[x],a,b)
        for p in range(L):
            mx=maxima[p]
            if not np.isfinite(mx):out[x,p]=-np.inf;continue
            total=0.;e1=0.;e2=0.;e22=0.;mean=0.;var=0.
            for q in range(L):
                w=np.exp(H[x,q]-pen[p,q]-mx)
                if w==0:continue
                new=total+w
                if mode==1:
                    c1=D1[p,q];c2=D2[p,q]
                    e1+=w*(E1[x,q]+c1);e2+=w*(E2[x,q]+c2)
                    e22+=w*(E22[x,q]+2*c2*E2[x,q]+c2*c2)
                elif mode==3:
                    mean+=w*M[x,q];var+=w*(V[x,q]+D2[p,q]*M[x,q])
                elif mode==2:
                    z=M[x,q]+g1*D1[p,q]+g2*D2[p,q];delta=z-mean
                    mean+=delta*w/new;var+=w*V[x,q]+delta*delta*total*w/new
                total=new
            out[x,p]=mx+np.log(total)
            if mode==1:o1[x,p]=e1/total;o2[x,p]=e2/total;o22[x,p]=e22/total
            elif mode==2:om[x,p]=mean;ov[x,p]=var/total
            elif mode==3:om[x,p]=mean/total;ov[x,p]=var/total
    return out,o1,o2,o22,om,ov

@njit(cache=True)
def dual_stats(alpha,beta,D):
    """Negative slack squared norm via sorted prefix mean/variance, O(L^3 log L)."""
    L=alpha.shape[0];neg2=0.;minimum=np.inf
    for x in range(L):
        for v in range(L):
            values=np.sort(alpha[x,:]+D[:,v])
            means=np.empty(L);ss=np.empty(L);mean=0.;var=0.
            for y in range(L):
                delta=values[y]-mean;mean+=delta/(y+1);var+=delta*(values[y]-mean)
                means[y]=mean;ss[y]=var
            for u in range(L):
                shift=beta[u,v]+D[x,u]
                minimum=min(minimum,values[0]+shift)
                count=np.searchsorted(values,-shift)
                if count:neg2+=ss[count-1]+count*(means[count-1]+shift)**2
    return neg2,minimum

class GridKernel:
    def __init__(self,L,spacing,gpu=False):
        self.L=L;self.spacing=spacing;self.gpu=gpu
        if gpu:
            import cupy as xp
            from gpu_kernels import stage_gpu
            self.stage=stage_gpu
        else:
            xp=np;self.stage=_stage
            try:
                import simd_grid;self.stage=simd_grid.make_stage(_stage,distance_max)   # SIMD stage (modes 0,1,3)
            except ImportError:pass
        self.xp=xp
        d=xp.arange(L,dtype=xp.float64)[:,None]-xp.arange(L,dtype=xp.float64)[None,:]
        self.D1=xp.abs(d)*spacing;self.D2=d*d*spacing**2
        self.zero=xp.zeros((L,L));self.cached=None
    def sync(self):
        if self.gpu:self.xp.cuda.get_current_stream().synchronize()
    def host(self,x):return self.xp.asnumpy(x) if self.gpu else np.asarray(x)
    def maximum(self,h,t1,t2):
        if self.gpu:
            from gpu_kernels import max_transform_gpu
            return max_transform_gpu(h.reshape(self.L,self.L),t1*self.spacing,t2*self.spacing**2)
        H=np.asarray(h).reshape(self.L,self.L)
        first=np.array([distance_max(row,t1*self.spacing,t2*self.spacing**2) for row in H])
        return np.array([distance_max(row,t1*self.spacing,t2*self.spacing**2) for row in first.T]).T
    def apply(self,h,t1,t2,mode=0,feature=None,g1=0.,g2=0.):
        # Signed coefficients use the exact quadratic-time one-coordinate
        # maximum fallback; contractions still require only O(L^3) work.
        key=(float(t1),float(t2))
        if key!=self.cached:
            self.pen=t1*self.D1+t2*self.D2;self.cached=key
        xp=self.xp;H=xp.ascontiguousarray(h.reshape(self.L,self.L));z=self.zero
        M=z if feature is None else feature.reshape(H.shape)
        data=(H,z,z,z,M,z)
        args=(self.pen,self.D1,self.D2,t1*self.spacing,t2*self.spacing**2,g1,g2,mode)
        data=self.stage(*data,*args)
        data=tuple(xp.ascontiguousarray(x.T) for x in data)
        data=self.stage(*data,*args)
        return tuple(x.T for x in data)
