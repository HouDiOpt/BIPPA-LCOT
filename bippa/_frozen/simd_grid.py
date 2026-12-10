"""CPU stage of the separable grid contraction (B1 early steps) by simd_p1.vstage for modes 0, 1, 3; mode 2 and the
GPU are unchanged. The per-line maxima are computed by a verbatim copy of vendor/grid/kernels.distance_max (numba,
cached), so the stabilisation is the same."""
import ctypes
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
def maxima(H, a, b):
    L = H.shape[0]; out = np.empty_like(H)
    for x in range(L): out[x] = distance_max(H[x], a, b)
    return out


def make_stage(numba_stage, distance_max_unused=None):
    import simd_p1
    if not simd_p1.enabled(): return numba_stage
    lib = simd_p1.lib(); p = lambda a_: ctypes.c_void_p(a_.ctypes.data)

    def stage(H, E1, E2, E22, M, V, pen, D1, D2, a, b, g1, g2, mode):
        if mode == 2: return numba_stage(H, E1, E2, E22, M, V, pen, D1, D2, a, b, g1, g2, mode)
        c = lambda x: np.ascontiguousarray(x, dtype=float)
        H, E1, E2, E22, M, V, pen, D1, D2 = (c(x) for x in (H, E1, E2, E22, M, V, pen, D1, D2))
        L = H.shape[0]; MX = maxima(H, a, b)
        outs = [np.empty_like(H) for _ in range(6)]
        lib.vstage(ctypes.c_int(L), *(p(x) for x in (H, E1, E2, E22, M, V, pen, D1, D2, MX)), ctypes.c_int(int(mode)), *(p(x) for x in outs))
        return tuple(outs)
    return stage
