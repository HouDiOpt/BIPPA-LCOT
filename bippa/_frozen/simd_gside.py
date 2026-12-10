"""SIMD kernels for the CPU generic multi-row bounded route (C1 class; gside.py installed first).

Replaces: gside_cpu.geval -> gsimd.geval_v (same Newton evaluation, vectorised passes); k.project -> simd_p1.vroots on
the cached base G (x_ij = la_i + lb_j + G_ij - log U_ij; columns from a cached G^T); k.stats and
generic_stats.observe -> gsimd.gkkt (same statistics, one fused pass). Iterates equal to rounding level.
"""
import ctypes, hashlib, os, subprocess, time, types
from pathlib import Path
import numpy as np

_L = None


def lib():
    global _L
    if _L is None:
        here = Path(__file__).parent; src = here / 'gsimd.cpp'; vec = here / 'gside_vec.cpp'
        key = hashlib.sha256(src.read_bytes() + vec.read_bytes()).hexdigest()[:16]
        cache = Path('/tmp') / ('lcot34-native-' + str(os.getuid())); cache.mkdir(exist_ok=True); so = cache / f'gsimd-{key}.so'
        if not so.exists():
            tmp = cache / f'gsimd-{key}.{os.getpid()}'
            subprocess.run(['g++', '-O3', '-march=native', '-std=c++17', '-ffast-math', '-fopenmp-simd', '-fPIC', '-c', str(vec), '-o', str(tmp) + '.v.o'], check=True)
            subprocess.run(['g++', '-O3', '-march=native', '-std=c++17', '-fopenmp-simd', '-fno-math-errno', '-fno-trapping-math', '-mprefer-vector-width=512', '-fPIC', '-c', str(src),
                            '-o', str(tmp) + '.c.o'], check=True)
            subprocess.run(['g++', '-shared', str(tmp) + '.c.o', str(tmp) + '.v.o', '-o', str(tmp) + '.so', '-lmvec', '-lm'], check=True)
            Path(str(tmp) + '.so').replace(so)
        _L = ctypes.CDLL(str(so))
    return _L


def _p(a): return ctypes.c_void_p(a.ctypes.data)
def _c(a): return np.ascontiguousarray(a, dtype=float)


def install(en):
    k = en.k
    if k.gpu or not getattr(k, 'generic_side34', False) or not hasattr(k, 'gside_G'): return []
    import gside, simd_p1, generic_stats
    L = lib(); V = simd_p1.lib(); done = []
    gl = gside._lib(); gl.geval = L.geval_v; done.append('geval')
    m, n, R = k.m, k.n, len(k.rows); spec = k.centring
    a = _c(k.a); b = _c(k.b); cap = float(k.capacity); ca = cap * a
    ga = np.log(cap) + np.log(a); gb = np.log(cap) + np.log(b); la_, lb_ = np.log(a), np.log(b)
    Mraw = np.array([M.ctypes.data for M in k.gside_raw], dtype=np.int64)
    Mcen = np.array([M.ctypes.data for M in k.gside_centred], dtype=np.int64)
    GT = {}
    orig_project, orig_stats = k.project, k.stats

    def gT(g):
        key = id(g)
        if key not in GT:
            if len(GT) >= 1: GT.clear()
            t = np.empty((n, m)); V.vtranspose(_p(g), ctypes.c_int(m), ctypes.c_int(n), _p(t)); GT[key] = (g, t)
        return GT[key][1]

    def usable(state): return state.anchor is None and len(state.sw) == R

    def project(self, state, target, axis, initial, deadline):
        if not usable(state): return orig_project(state, target, axis, initial, deadline)
        g = k.gside_G(state); la = _c(state.la); lb = _c(state.lb)
        if axis == 1: M, lout, lin, gout, gin, win = g, la, lb, ga, lb_, b
        else: M, lout, lin, gout, gin, win = gT(g), lb, la, gb, la_, a
        out = np.empty(M.shape[0]); cnt = ctypes.c_int64()
        code = V.vroots(_p(M), ctypes.c_int(M.shape[0]), ctypes.c_int(M.shape[1]), _p(lout), _p(lin), ctypes.c_double(-1.), _p(gout), _p(gin), _p(win),
                        ctypes.c_double(float(win.sum())), ctypes.c_double(cap), ctypes.c_void_p(0), ctypes.c_void_p(0), _p(_c(target)), _p(_c(initial)),
                        ctypes.c_double(k.root_tol), ctypes.c_double(float(deadline)), _p(out), ctypes.byref(cnt))
        k.root_steps += cnt.value
        if code == -2: raise TimeoutError('SIMD root deadline')
        if code: raise RuntimeError('SIMD root failed at row ' + str(code - 1))
        return out
    k.project = types.MethodType(project, k); done.append('project')

    def dense(state, w, scale, ea, eb):
        g = k.gside_G(state); cen = k.side_block is spec['centred']
        row = np.empty(m); col = np.empty(n); side = np.empty(R); sums = np.empty(8); mn = ctypes.c_double(); cm = ctypes.c_double()
        L.gkkt(ctypes.c_int(m), ctypes.c_int(n), ctypes.c_int(R), _p(_c(state.la)), _p(_c(state.lb)), _p(g), _p(k.C), ctypes.c_double(scale),
               _p(_c(ea)), _p(_c(eb)), _p(_c(w)), _p(Mcen if cen else Mraw), _p(ca), _p(b), _p(row), _p(col), _p(side), _p(sums),
               ctypes.byref(mn), ctypes.byref(cm))
        return row, col, side, sums, mn.value, cm.value

    def stats(self, state, moments=False):
        if moments or not usable(state): return orig_stats(state, moments)
        row, col, side, *_ = dense(state, np.zeros(R), 1., np.zeros(m), np.zeros(n))
        return row, col, [np.array([s]) for s in side], np.zeros(n), np.zeros(())
    k.stats = types.MethodType(stats, k); done.append('stats')

    orig_obs = generic_stats.observe
    def observe(en_, reference=None):
        kk = en_.k
        if kk is not k or not usable(en_.q) or k.side_block is not spec['original']: return orig_obs(en_, reference)
        if hasattr(k, 'root_failed'): assert int(k.root_failed[0]) == 0
        xp = np; scale = en_.objective_scale
        if not hasattr(en_, '_cost_norm23'): en_._cost_norm23 = float(np.linalg.norm(k.C)) * scale
        w = np.array([float(np.asarray(v).ravel()[0]) for v in en_.w])
        row, col, sv, sums, minimum, compmax = dense(en_.q, w, float(scale), np.asarray(en_.a, float), np.asarray(en_.b, float))
        side = [np.array([s]) for s in sv]; en_._kres = (row, col, side)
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
        values=xp.stack([xp.asarray(x,dtype=float) for x in vals.values()]);assert np.isfinite(values).all()
        result=dict(zip(vals,map(float,values)));en_._dual_bound23=dobj
        result['relative_objective_error']=None if reference is None else abs(result['pobj']-reference)/max(abs(reference),1e-12)
        return result
    generic_stats.observe = observe; generic_stats._kres_patched = True; done.append('observe')
    return done
