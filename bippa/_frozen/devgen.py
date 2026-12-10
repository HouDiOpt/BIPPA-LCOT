"""Device-side construction of cost blocks.

fill(out, cost, xp, block): out[:] = the dense cost matrix, with the values of lcot_bench Cost.block bit for bit.
On the GPU the 'uniform_pcg64' kind is replayed by pcg_gpu (numpy PCG64 stream, exact FP64) and the 'outer' kind is
formed on the device; the scaling c * multiplier / scale is applied with the same two IEEE operations as on the host.
Other kinds (and the CPU) use the host blocks, as before.
"""
import numpy as np

_GEN = {}


class _One:
    """pcg_gpu replay of one uniform_pcg64 Cost (seed, offset, n); values r in [0, 1) before scaling."""
    def __init__(self, cost, cp):
        import pcg_gpu
        d = cost.data; mod = cp.RawModule(code=pcg_gpu.SRC, options=('--std=c++11',)); self.kb = mod.get_function('block')
        st = np.random.PCG64(int(d['seed'])).state['state']
        self.T = cp.asarray(pcg_gpu._table(pcg_gpu.Uniform.MULT, int(st['inc']))); s0 = int(st['state'])
        self.s0h = np.uint64(s0 >> 64); self.s0l = np.uint64(s0 & ((1 << 64) - 1)); self.off = np.uint64(int(d.get('offset', 0)))
        self.n = int(d['n']); self.cp = cp

    def block(self, out, s, e):
        nr = e - s; n = self.n; tot = nr * ((n + 63) // 64)
        self.kb(((tot + 127) // 128,), (128,), (self.s0h, self.s0l, self.T, self.off, np.int64(n), np.int64(s), np.int64(nr), out, 1.0))


def _key(cost):
    d = cost.data
    return (int(d['seed']), int(d.get('offset', 0)), int(d['n']))


def fill(out, cost, xp, block=512, rows=None):
    """out (m x n device or host array) <- cost.block rows; rows=(s, e) fills only out[0:e-s] with rows s:e."""
    m = out.shape[0] if rows is None else rows[1] - rows[0]; r0 = 0 if rows is None else rows[0]
    gpu = xp is not np
    if gpu and cost.kind == 'uniform_pcg64':
        g = _GEN.get(_key(cost))
        if g is None: g = _GEN[_key(cost)] = _One(cost, xp)
        assert out.flags.c_contiguous and out.shape[1] == g.n
        g.block(out[:m], r0, r0 + m)
        mult = float(cost.data.get('multiplier', 1.))
        if mult != 1.: out[:m] *= mult
        if cost.scale != 1.: out[:m] /= cost.scale
        return out
    if gpu and cost.kind == 'outer':
        f = xp.asarray(cost.data['f'], dtype=float); gg = xp.asarray(cost.data['g'], dtype=float)
        mult = float(cost.data.get('multiplier', 1.))
        for s in range(0, m, block):
            e = min(m, s + block); c = f[r0 + s:r0 + e, None] * gg[None, :]
            out[s:e] = c * mult / cost.scale
        return out
    if gpu and cost.kind == 'l1':
        # host: sum(|x_ik - y_jk| for k) * multiplier / scale; the same elementwise operations in the same order
        x = xp.asarray(cost.data['x'], dtype=float); y = xp.asarray(cost.data['y'], dtype=float); mult = float(cost.data.get('multiplier', 1.))
        for s in range(0, m, block):
            e = min(m, s + block); xs = x[r0 + s:r0 + e]; c = 0
            for k in range(x.shape[1]): c = c + xp.abs(xs[:, k, None] - y[None, :, k])
            out[s:e] = c * mult / cost.scale
        return out
    if gpu and cost.kind == 'sqeuclidean' and _sq_fill(out, cost, xp, block, r0, m): return out
    for s in range(0, m, block):
        e = min(m, s + block); out[s:e] = xp.asarray(cost.block(r0 + s, r0 + e))
    return out


_SQ = {}
_SQK = r'''
extern "C" __global__ void sqd(long long nr,long long n,int dim,const double* x,const double* y,const double* sx,const double* sy,
 double mult,double scale,int mode,double* out){
 long long e=blockIdx.x*(long long)blockDim.x+threadIdx.x;if(e>=nr*n)return;long long i=e/n,j=e-i*n;
 const double* xi=x+i*dim;const double* yj=y+j*dim;double t;
 if(mode==0){t=__dmul_rn(xi[0],yj[0]);for(int k=1;k<dim;k++)t=__dadd_rn(t,__dmul_rn(xi[k],yj[k]));}
 else{t=__dmul_rn(xi[0],yj[0]);for(int k=1;k<dim;k++)t=__fma_rn(xi[k],yj[k],t);}
 double v=__dsub_rn(__dadd_rn(sx[i],sy[j]),__dmul_rn(2.,t));v=v>0.?v:0.;
 out[e]=__ddiv_rn(__dmul_rn(v,mult),scale);
}
'''


def _sq_fill(out, cost, xp, block, r0, m):
    """Device sqeuclidean: host max((x*x).sum(1) + (y*y).sum(1) - 2 x y^T, 0) * multiplier / scale. The inner
    product goes through BLAS on the host, so the device form (plain or fused multiply-add) is chosen by a bitwise
    comparison with host blocks (first, middle and last rows); None of them equal: host path (returns False)."""
    cp = xp; d = cost.data
    x = np.asarray(d['x'], dtype=float); y = np.asarray(d['y'], dtype=float)
    if x.ndim != 2 or x.shape[1] > 8: return False
    mult = float(d.get('multiplier', 1.)); scale = float(cost.scale)
    if 'k' not in _SQ: _SQ['k'] = cp.RawKernel(_SQK, 'sqd')
    K = _SQ['k']; xd = cp.asarray(x); yd = cp.asarray(y); n = y.shape[0]
    sx = cp.asarray((x * x).sum(1)); sy = cp.asarray((y * y).sum(1))       # host row sums (exact replicas)
    def run(dst, s, e, mode):
        nr = e - s; K((((nr * n) + 255) // 256,), (256,), (np.int64(nr), np.int64(n), np.int32(x.shape[1]), xd[s:e], yd, sx[s:e], sy,
                                                             mult, scale, np.int32(mode), dst))
    rows = [(0, min(64, m)), (max(0, m // 2 - 32), min(m, m // 2 + 32)), (max(0, m - 64), m)]
    key = (id(d['x']), id(d['y']), x.shape, y.shape, float(x.ravel()[0]), float(y.ravel()[-1]))
    mode = _SQ.get(key)
    if mode is None:
        for md in (0, 1):
            ok = True
            for (s, e) in rows:
                t = cp.empty((e - s, n)); run(t, r0 + s, r0 + e, md)
                if not bool((t.get() == cost.block(r0 + s, r0 + e)).all()): ok = False; break
            if ok: mode = md; break
        _SQ[key] = mode if mode is not None else -1
    if mode is None or mode < 0: return False
    for s in range(0, m, block):
        e = min(m, s + block); run(out[s:e], r0 + s, r0 + e, mode)
    return True
