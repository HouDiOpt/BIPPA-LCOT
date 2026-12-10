"""Procedural scalar side rows for capLCOT on the GPU: no m x n coefficient array is stored.

LazyRow(kind, ...) indexes like the dense device array it replaces:
  M[s:e]            -> rows s:e (generated),
  M[rs, cs]         -> rows rs, columns cs (two slices),
  M[Fi, Fj]         -> gathered entries (index arrays),
  M.shape, M.dtype.
Kinds: 'uniform' (Cost kind uniform_pcg64: bitwise numpy replay, pcg_gpu.Uniform) and 'geo' (l1 / sqeuclidean from
coordinates, the lcot_bench formulas). Both carry the cost's multiplier / scale, so values equal Cost.block exactly.

install_phase1(pb): before phase1.make, replace generic_side.install_kernel by a copy whose operator cache holds
LazyRows for the uniform rows.
engine_rows(pb, cp): the LazyRow list for engine_cap.Model(pb, cp, reuse=(C, scale, rows)).
"""
import copy, types
import numpy as np


class LazyRow:
    def __init__(self, kind, shape, cp, gen=None, idx=None, x=None, y=None, f=1., geo=None):
        self.kind, self.shape, self.cp, self.gen, self.idx = kind, tuple(shape), cp, gen, idx
        self.x, self.y, self.f, self.geo = x, y, f, geo; self.dtype = np.dtype(np.float64); self.ndim = 2

    def _rows(self, s, e, cs=slice(None)):
        if self.kind == 'uniform':
            B = self.gen.block(self.idx, s, e)
            return B if cs == slice(None) else B[:, cs]
        cp = self.cp; x, y = self.x[s:e], self.y[cs]
        if self.geo == 'sqeuclidean':
            v = cp.maximum((x * x).sum(1)[:, None] + (y * y).sum(1)[None, :] - 2 * x @ y.T, 0)
        else:
            v = sum(cp.abs(x[:, k, None] - y[None, :, k]) for k in range(x.shape[1]))
        return v * self.f

    def gather(self, Fi, Fj):
        cp = self.cp
        if self.kind == 'uniform': return self.gen.gather(self.idx, Fi, Fj)
        x, y = self.x[Fi], self.y[Fj]
        if self.geo == 'sqeuclidean':
            v = cp.maximum((x * x).sum(1) + (y * y).sum(1) - 2 * (x * y).sum(1), 0)
        else:
            v = cp.abs(x - y).sum(1)
        return v * self.f

    def __getitem__(self, key):
        m = self.shape[0]
        if isinstance(key, slice):
            s, e, st = key.indices(m); assert st == 1; return self._rows(s, e)
        a, b = key
        if isinstance(a, slice):
            s, e, st = a.indices(m); assert st == 1; return self._rows(s, e, b)
        return self.gather(a, b)


def _lazy(pb, cp, gen):
    """One LazyRow per side row of pb (None for a row that is not procedural)."""
    from lcot_bench.model import Cost
    out = []
    for k, r in enumerate(pb.rows):
        if r.kind != 'cost': out.append(None); continue
        c = Cost(**r.data['cost'])
        if c.kind == 'uniform_pcg64': out.append(LazyRow('uniform', pb.shape, cp, gen=gen, idx=k))
        elif c.kind in ('l1', 'sqeuclidean'):
            out.append(LazyRow('geo', pb.shape, cp, x=cp.asarray(c.data['x'], dtype=float), y=cp.asarray(c.data['y'], dtype=float),
                               f=float(c.data.get('multiplier', 1.)) / c.scale, geo=c.kind))
        else: out.append(None)
    return out


_GEN = {}


def generator(pb, cp):
    key = id(pb)
    if key not in _GEN:
        from pcg_gpu import Uniform
        _GEN[key] = Uniform(pb, cp)
    return _GEN[key]


def engine_rows(pb, cp):
    return _lazy(pb, cp, generator(pb, cp))


def install_phase1(pb):
    """generic_side.install_kernel with procedural operator caches for uniform rows (GPU only)."""
    import generic_side
    orig = generic_side.install_kernel

    def install_kernel(vector):
        if getattr(vector.Kernel, '_general34_installed', False): return
        orig(vector)
        gen_init = vector.Kernel.__init__

        def initialize(k, pb_, gpu, cfg):
            if not (gpu and generic_side.required(pb_)): return gen_init(k, pb_, gpu, cfg)
            # build with the uniform rows hidden (no host generation, no device array), then attach LazyRows
            proxy = copy.copy(pb_); rows = []; hidden = []
            for j, r in enumerate(pb_.rows):
                if r.kind == 'cost' and r.data['cost']['kind'] == 'uniform_pcg64':
                    rr = copy.copy(r); rr.data = dict(cost=dict(kind='l1', data=dict(x=np.zeros((1, 1)), y=np.zeros((1, 1))), scale=1.))
                    rows.append(rr); hidden.append(j)
                else: rows.append(r)
            proxy.rows = rows
            gen_init(k, proxy, gpu, cfg); k.pb = pb_
            lazy = _lazy(pb_, k.xp, generator(pb_, k.xp))
            for j in hidden:
                k.operator_cache34[j] = lazy[j]; k.rows[j].cost_kind = 'uniform_pcg64'
                k.rows[j].host_cost = None; k.rows[j].data = {}
        vector.Kernel.__init__ = initialize
    generic_side.install_kernel = install_kernel
