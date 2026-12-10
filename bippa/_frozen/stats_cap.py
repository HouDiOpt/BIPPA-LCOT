"""Fused CPU statistics for bounded Phase I with at most one rowwise constraint.

observe(en): cheap.observe for the vector route with its per-block numpy loop replaced by engine_cap_cpu.kktb,
a one-to-one C++ port of cheap's CUDA 'kkt' kernel; the host tail is copied from cheap.observe unchanged.
install_kstats(en): Kernel.stats (moments=False) by engine_cap_cpu.qsums. The frozen package files are not changed."""
import ctypes, types
import numpy as np


def _vp(a): return ctypes.c_void_p(a.ctypes.data) if a is not None else ctypes.c_void_p(0)


def applies(en):
    k = en.k
    if k.gpu or not k.finite or getattr(k, 'generic_side34', False) or getattr(k, 'dense_u', False): return False
    rows = en.side.rows if getattr(en, 'side', None) is not None else []
    if len(rows) > 1: return False
    if rows and not (rows[0].kind == 'rowwise' and bool(np.all(rows[0].data['X'] == 0))): return False
    return getattr(en.q, 'anchor', None) is None and len(en.q.sw) == len(rows)


def _state(en, q):
    k = en.k; rows = en.side.rows
    sw = np.ascontiguousarray(q.sw[0]) if rows else None; V = np.ascontiguousarray(rows[0].data['V'][:, 0]) if rows else None
    return np.ascontiguousarray(q.la), np.ascontiguousarray(q.lb), sw, V


def observe(en, reference=None):
    from engine_cap import _cpu_lib
    L = _cpu_lib(); k = en.k; cp = np; scale = en.objective_scale
    if not hasattr(en, '_kkt23'):
        en._kkt23 = (np.empty((k.m, 12)), np.zeros(k.n), np.zeros(1)); en._cost_norm23 = float(np.linalg.norm(k.C)) * scale
    stats, col, zero = en._kkt23; col.fill(0)
    side = 0; w = zero
    if en.side.rows: side = 2; w = en.w[0]
    la, lb, sw, V = _state(en, en.q)
    assert k.C.flags.c_contiguous
    L.kktb(ctypes.c_int(k.m), ctypes.c_int(k.n), _vp(la), _vp(lb), _vp(sw), _vp(V), ctypes.c_double(float(en.q.T)), _vp(k.C),
           _vp(k.a), _vp(k.b), _vp(np.ascontiguousarray(en.a)), _vp(np.ascontiguousarray(en.b)),
           _vp(np.ascontiguousarray(w) if side else None), ctypes.c_double(scale), ctypes.c_double(k.capacity), _vp(col), _vp(stats))
    # ---- host tail: cheap.observe, unchanged ----
    rm=cp.concatenate((stats[:,0]-k.a,col-k.b));rhs=cp.concatenate((k.a,k.b))
    em=cp.linalg.norm(rm)/(1+cp.linalg.norm(rhs))
    sums=stats.sum(0);dobj=-scale*(k.a@en.a+k.b@en.b)-sums[2]
    side2=rhs2=sign2=comp2=0.;sideinf=compmax=0.
    if side:
        row=en.side.rows[0];ww=scale*w
        res=(stats[:,10] if side==2 else stats[:,10].sum(keepdims=True))-row.rhs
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
    ed=cp.maximum(cp.sqrt(sums[7]),cp.sqrt(sign2))/(1+en._cost_norm23)
    po=sums[1];eg=cp.abs(po-dobj)/(1+cp.abs(po)+cp.abs(dobj))
    values=dict(pobj=po,dobj=dobj,eta_p=ep,eta_d=ed,eta_g=eg,
        eta_max=cp.maximum(ep,cp.maximum(ed,eg)),eta_marg=em,eta_cap=ec,eta_side=es,
        min_full_reduced_cost=stats[:,8].min(),dual_sign_violation=cp.sqrt(sign2),
        complementarity_l2=cp.sqrt(sums[3]+comp2),complementarity_max=cp.maximum(stats[:,9].max(),compmax),
        primal_marginal_violation_linf=cp.abs(rm).max(),primal_side_violation_linf=cp.asarray(sideinf))
    numbers=k.host(cp.stack([cp.asarray(v) for v in values.values()]))
    result=dict(zip(values,map(float,numbers)))
    result['relative_objective_error']=None if reference is None else abs(result['pobj']-reference)/max(abs(reference),1e-12)
    en._dual_bound23=dobj-k.a@stats[:,11] if not k.finite else dobj
    return result


def install_kstats(en):
    from engine_cap import _cpu_lib
    k = en.k; orig = k.stats; rows = en.side.rows
    def stats(self, state, moments=False):
        if moments or getattr(state, 'anchor', None) is not None or len(state.sw) != len(rows): return orig(state, moments)
        L = _cpu_lib(); la, lb, sw, V = _state(en, state)
        row = np.empty(k.m); col = np.zeros(k.n); sd = np.empty(k.m)
        L.qsums(ctypes.c_int(k.m), ctypes.c_int(k.n), _vp(la), _vp(lb), _vp(sw), _vp(V), ctypes.c_double(float(state.T)), _vp(k.C),
                _vp(k.a), _vp(k.b), ctypes.c_double(k.capacity), _vp(row), _vp(col), _vp(sd))
        side = [sd] if rows else []
        return row, col, side, np.zeros(k.n), np.zeros(())
    k.stats = types.MethodType(stats, k)
