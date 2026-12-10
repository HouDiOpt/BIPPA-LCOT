"""Opt-in exact duplicate-row/column aggregation presolve for side-constrained LCOT.

Rows i, i' are duplicates when every matrix of the instance (cost, every 'cost' side row) has identical rows i and i'
and, for a row-wise row, X_i = X_i' and rhs_i / a_i = rhs_i' / a_i'. Columns likewise (row-wise row: V_j = V_j').
Exact equality only, no tolerance. Classes are merged with summed marginals; the reduced instance is solved, and
P_ij = a_i b_j / (a_C b_K) P_CK, alpha_i = alpha_C, beta_j = beta_K, w unchanged (row-wise w_i = w_C) expand it to an
exact point of the original instance (marginals, side rows, cost and reduced costs carry over block by block).

Detection is two-stage: a signature on SAMPLE columns (rows) prunes, and only rows (columns) whose signatures collide
are compared in full. Instances with capacities or 'le' marginals are left unchanged.
"""
import numpy as np
from lcot_bench.model import Cost, Rows, Instance

SAMPLE = 8


def _cols(cost, J):
    """cost[:, J] for every row (cheap for every kind)."""
    d = cost.data; mult = float(d.get('multiplier', 1.)) / cost.scale
    if cost.kind == 'outer': return d['f'][:, None] * d['g'][None, J] * mult
    if cost.kind == 'dense': return np.asarray(d['C'])[:, J] * mult
    if cost.kind in ('sqeuclidean', 'l1'):
        x, y = d['x'], d['y'][J]
        c = np.maximum((x * x).sum(1)[:, None] + (y * y).sum(1)[None, :] - 2 * x @ y.T, 0) if cost.kind == 'sqeuclidean' \
            else sum(np.abs(x[:, k, None] - y[None, :, k]) for k in range(x.shape[1]))
        return c * mult
    if cost.kind == 'uniform_pcg64':
        m, n = int(d['m']), int(d['n']); out = np.empty((m, len(J))); off = int(d.get('offset', 0))
        for i in range(m):
            bit = np.random.PCG64(int(d['seed'])); bit.advance(off + i * n)
            out[i] = np.random.Generator(bit).random(max(J) + 1)[J]
        return out * mult
    raise ValueError(cost.kind)


def _rows(cost, I):
    return np.concatenate([cost.block(i, i + 1) for i in I])


def _costs(pb):
    return [pb.cost] + [Cost(**r.data['cost']) for r in pb.rows if r.kind == 'cost']


def _unique_rows(A):
    """Inverse labels of np.unique(A, axis=0, return_inverse=True) (same lexicographic order, same float equality)
    from one lexicographic sort of the rows (Python lists) and a comparison of consecutive rows; avoids the n-field structured dtype of np.unique(axis=0)."""
    A = np.asarray(A)
    if A.shape[0] < 2: return np.zeros(A.shape[0], dtype=np.intp)
    if A.shape[0] > 16: return np.unique(A, axis=0, return_inverse=True)[1].ravel()   # large groups: one call, overhead amortized
    rows = A.tolist(); order = np.array(sorted(range(A.shape[0]), key=rows.__getitem__), dtype=np.intp); S = A[order]
    new = np.empty(A.shape[0], dtype=bool); new[0] = False; new[1:] = np.any(S[1:] != S[:-1], axis=1)
    inv = np.empty(A.shape[0], dtype=np.intp); inv[order] = np.cumsum(new)
    return inv


def _classes(sig, full, inv=None):
    """Group indices with equal signature rows, then split each group by exact equality of full(idx) rows.
    inv: np.unique(sig, axis=0, return_inverse=True)[1] when already computed."""
    if inv is None: _, inv = np.unique(sig, axis=0, return_inverse=True)
    inv = inv.ravel()
    cls = inv.copy(); nxt = inv.max() + 1
    order = np.argsort(inv, kind='stable'); bounds = np.flatnonzero(np.diff(inv[order])) + 1
    for g in np.split(order, bounds):
        if g.size < 2: continue
        sub = _unique_rows(full(g))
        for s in range(1, sub.max() + 1): cls[g[sub == s]] = nxt; nxt += 1
    _, cls = np.unique(cls, return_inverse=True)
    return cls.ravel()


def detect(pb):
    """Row and column class labels, or None when the instance is not handled or has no duplicates."""
    m, n = pb.shape
    if pb.marginal_sense != 'eq' or len(pb.cap_u) or pb.cap_product: return None
    if any(r.kind not in ('cost', 'rowwise') for r in pb.rows): return None
    costs = _costs(pb); rw = [r for r in pb.rows if r.kind == 'rowwise']
    J = np.arange(min(SAMPLE, n)); I = np.arange(min(SAMPLE, m))       # first columns/rows: cheap for procedural costs
    # signatures matrix by matrix; stop as soon as all rows (columns) are distinct: no duplicates on that side
    def sig(parts, size):
        acc = []
        for part in parts:
            acc.append(part())
            if len(np.unique(np.hstack(acc), axis=0)) == size: return None
        return np.hstack(acc)
    rparts = [lambda c=c: _cols(c, J) for c in costs] + [f for r in rw for f in (lambda r=r: r.data['X'], lambda r=r: (r.rhs / pb.a)[:, None])]
    cparts = [lambda c=c: _rows(c, I).T for c in costs] + [lambda r=r: r.data['V'] for r in rw]
    rs = sig(rparts, m); cs = sig(cparts, n)
    # ot-fast: second signature on SAMPLE evenly spaced columns (rows), only when the first one collides; if it separates
    # every colliding index on both sides there are no duplicates (the full comparison below would find none either).
    # Otherwise the full comparison runs on the first signature exactly as before (same classes and labels).
    # The largest colliding group is tested first, so true duplicates send the run to the full comparison at once.
    def groups(first):
        if first is None: return None
        _, inv, cnt = np.unique(first, axis=0, return_inverse=True, return_counts=True); return inv.ravel(), cnt
    def none_left(first, extra, pre):
        inv, cnt = pre; hit = cnt[inv] > 1
        if not hit.any(): return True
        for idx in (np.flatnonzero(inv == int(np.argmax(cnt))), np.flatnonzero(hit)):
            both = np.hstack([first[idx]] + [e(idx) for e in extra])
            if len(np.unique(both, axis=0)) < len(idx): return False
        return True
    J2 = np.unique(np.linspace(0, n - 1, SAMPLE).astype(int)); I2 = np.unique(np.linspace(0, m - 1, SAMPLE).astype(int))
    rg, cg = groups(rs), groups(cs)
    if (rs is None or none_left(rs, [lambda h, c=c: _cols(c, J2)[h] for c in costs], rg)) and \
            (cs is None or none_left(cs, [lambda h, c=c: _rows(c, I2).T[h] for c in costs], cg)): return None
    if rs is None and cs is None: return None
    # full comparison: a rank-one cost row is determined by f_i (column: g_j), other kinds by their full rows/columns
    rfull = lambda c, g: c.data['f'][g, None] if c.kind == 'outer' else np.concatenate([c.block(i, i + 1) for i in g])
    cfull = lambda c, g: c.data['g'][g, None] if c.kind == 'outer' else _cols(c, g).T
    rcls = np.arange(m) if rs is None else _classes(rs, lambda g: np.hstack([rfull(c, g) for c in costs]
                                                           + [np.hstack([r.data['X'][g], (r.rhs / pb.a)[g, None]]) for r in rw]), rg[0])
    ccls = np.arange(n) if cs is None else _classes(cs, lambda g: np.hstack([cfull(c, g) for c in costs] + [r.data['V'][g] for r in rw]), cg[0])
    if rcls.max() + 1 == m and ccls.max() + 1 == n: return None
    return rcls, ccls


class Reduced:
    def __init__(self, pb, rcls, ccls):
        self.pb = pb; self.rcls, self.ccls = rcls, ccls; m, n = pb.shape
        R, K = rcls.max() + 1, ccls.max() + 1
        self.ri = np.array([np.flatnonzero(rcls == c)[0] for c in range(R)]); self.cj = np.array([np.flatnonzero(ccls == k)[0] for k in range(K)])
        self.aC = np.bincount(rcls, weights=pb.a, minlength=R); self.bK = np.bincount(ccls, weights=pb.b, minlength=K)
        def red(c):
            if c.kind == 'outer':
                d = dict(c.data); d['f'] = c.data['f'][self.ri]; d['g'] = c.data['g'][self.cj]; return Cost('outer', d, c.scale)
            C = np.concatenate([c.block(i, i + 1) for i in self.ri])[:, self.cj] * c.scale
            return Cost('dense', dict(C=C), c.scale)
        rows = []
        for r in pb.rows:
            if r.kind == 'cost':
                rc = red(Cost(**r.data['cost']))
                rows.append(Rows('cost', dict(cost=dict(kind=rc.kind, data=rc.data, scale=rc.scale)), r.rhs.copy(), r.sense, r.epsilon, r.name))
            else:
                d = dict(V=r.data['V'][self.cj], X=r.data['X'][self.ri])
                rows.append(Rows('rowwise', d, np.bincount(rcls, weights=r.rhs, minlength=R), r.sense, r.epsilon, r.name))
        self.red = Instance(a=self.aC, b=self.bK, cost=red(pb.cost), rows=rows, marginal_sense='eq', manifest=dict(pb.manifest))

    def expand(self, pt, xp):
        """Point of the reduced instance -> point of the original instance (same dict layout as FreeSet.point)."""
        rc, cc = xp.asarray(self.rcls), xp.asarray(self.ccls)
        fa = xp.asarray(self.pb.a / self.aC[self.rcls]); fb = xp.asarray(self.pb.b / self.bK[self.ccls])
        P = _expand_cpu(pt['P'], self.rcls, self.ccls, fa, fb) if xp is np else _expand_gpu(pt['P'], self.rcls, self.ccls, fa, fb)   # fused pass
        if P is None: P = xp.asarray(pt['P'])[rc][:, cc] * fa[:, None] * fb[None, :]
        w = [xp.asarray(v)[rc] if r.kind == 'rowwise' else v for v, r in zip(pt['w'], self.pb.rows)]
        return dict(P=P, z=pt['z'], alpha=xp.asarray(pt['alpha'])[rc], beta=xp.asarray(pt['beta'])[cc], w=w, lambdas=pt['lambdas'])


def certificate(d, pt):
    """Dense FP64 certificate of a full point on the original model d (engine.Model), as FreeSet.stats(dense=True)."""
    xp = d.xp; cm = d.cmax; m, n, R = d.m, d.n, d.R
    P = xp.asarray(pt['P']); A = xp.asarray(pt['alpha']) / cm; B = xp.asarray(pt['beta']) / cm
    XR = xp.asarray(pt['w'][d.rw['owner']]).ravel() / cm if d.rw is not None else xp.zeros(m)
    W = np.array([float(xp.asarray(pt['w'][u['owner']]).ravel()[0]) for u in d.scal]) / cm
    row = P.sum(1); col = P.sum(0)
    em = float(xp.linalg.norm(xp.concatenate((row - d.a, col - d.b)))) / d.abnorm
    side2 = rhs2 = sign2 = 0.; dobj = -cm * float(d.a @ A + d.b @ B); po = 0.; neg2 = 0.; val = np.zeros(R)
    rwv = xp.zeros(m) if d.rw is not None else None
    fused = _cert_cpu(d, P, A, B, XR, W) if xp is np else _cert_gpu(d, P, A, B, XR, W)   # one fused pass, same sums
    if fused is not None: po, val, rwv_, neg2 = fused; rwv = rwv_ if rwv is not None else None
    for s in (range(0, m, 512) if fused is None else ()):
        e = min(m, s + 512); Pb = P[s:e]
        po += float((d.Cb(s, e) * Pb).sum())
        for r in range(R): val[r] += float((d.Db(r, s, e) * Pb).sum())
        if rwv is not None: rwv[s:e] = (d.Gb(s, e) * Pb).sum(1)
        Sb = d.S(s, e, A, B, XR, W); neg2 += float(xp.sum(xp.minimum(Sb, 0) ** 2)); del Sb
    if d.rw is not None:
        rw = d.rw; res = rwv - rw['rhs']; viol = xp.maximum(res, 0) if rw['le'] else res
        side2 += float(viol @ viol); rhs2 += float(rw['rhs'] @ rw['rhs']); xro = cm * XR; dobj -= float(rw['rhs'] @ xro)
        if rw['le']: sign2 += float(xp.sum(xp.minimum(xro, 0) ** 2))
    if R:
        res = val - d.rv; viol = np.where(d.lev, np.maximum(res, 0), res); side2 += float(viol @ viol); rhs2 += float(d.rv @ d.rv)
        Wo = cm * W; dobj -= float(d.rv @ Wo); sign2 += float(np.sum(np.where(d.lev, np.minimum(Wo, 0), 0) ** 2))
    po *= cm; es = np.sqrt(side2) / (1 + np.sqrt(rhs2))
    ed = max(np.sqrt(neg2 * cm * cm), np.sqrt(sign2)) / (1 + d.cost_norm)
    eg = abs(po - dobj) / (1 + abs(po) + abs(dobj)); ep = max(em, es)
    return dict(pobj=po, dobj=dobj, eta_p=ep, eta_d=ed, eta_g=eg, eta_max=max(ep, ed, eg))


def _expand_cpu(Pred, rcls, ccls, fa, fb):
    import ctypes, simd_p1
    if not simd_p1.enabled(): return None
    L = simd_p1.lib(); p = lambda a_: ctypes.c_void_p(a_.ctypes.data)
    Pred = np.ascontiguousarray(Pred, dtype=float); m, n = len(rcls), len(ccls); out = np.empty((m, n))
    L.dexpand(ctypes.c_int(m), ctypes.c_int(n), ctypes.c_int(Pred.shape[1]), p(Pred), p(np.ascontiguousarray(rcls, dtype=np.int64)),
              p(np.ascontiguousarray(ccls, dtype=np.int64)), p(np.ascontiguousarray(fa, dtype=float)), p(np.ascontiguousarray(fb, dtype=float)), p(out))
    return out


def _cert_cpu(d, P, A, B, XR, W):
    """Dense certificate sums (po, side values, row-wise values, sum min(S,0)^2) by simd_p1.dcert; None if not applicable."""
    import ctypes, simd_p1
    if not simd_p1.enabled() or not (isinstance(P, np.ndarray) and P.flags.c_contiguous and P.dtype == np.float64): return None
    L = simd_p1.lib(); vp = lambda a_: ctypes.c_void_p(0) if a_ is None else ctypes.c_void_p(a_.ctypes.data)
    m, n, R = d.m, d.n, d.R
    C = np.ascontiguousarray(d.C) if d.Cf is None else None; cf, cg = (None, None) if d.Cf is None else (np.ascontiguousarray(d.Cf[0]), np.ascontiguousarray(d.Cf[1]))
    keep = []
    def arr(x): x = np.ascontiguousarray(x, dtype=float); keep.append(x); return x.ctypes.data
    Mp = np.array([arr(u['M']) if 'M' in u else 0 for u in d.scal] or [0], dtype=np.int64)
    fp = np.array([arr(u['f'][0]) if 'f' in u else 0 for u in d.scal] or [0], dtype=np.int64)
    gp = np.array([arr(u['f'][1]) if 'f' in u else 0 for u in d.scal] or [0], dtype=np.int64)
    rw = d.rw; z = np.zeros(1); V = np.ascontiguousarray(rw['V'], dtype=float).ravel() if rw is not None else z
    X = np.ascontiguousarray(rw['X'], dtype=float).ravel() if rw is not None else z
    po = ctypes.c_double(); ng = ctypes.c_double(); val = np.zeros(max(R, 1)); rwv = np.zeros(m)
    L.dcert(ctypes.c_int(m), ctypes.c_int(n), ctypes.c_int(R), vp(P), vp(C), vp(cf), vp(cg), vp(Mp), vp(fp), vp(gp), ctypes.c_int(rw is not None),
            vp(V), vp(X), vp(np.ascontiguousarray(A, dtype=float)), vp(np.ascontiguousarray(B, dtype=float)), vp(np.ascontiguousarray(XR, dtype=float)),
            vp(np.ascontiguousarray(W, dtype=float)), ctypes.byref(po), vp(val), vp(rwv), ctypes.byref(ng))
    return po.value, val[:R].copy(), rwv, ng.value


def _expand_gpu(Pred, rcls, ccls, fa, fb):
    import simd_p1
    if not simd_p1.enabled(): return None
    import gfuse; return gfuse.dexpand_gpu(Pred, rcls, ccls, fa, fb)


def _cert_gpu(d, P, A, B, XR, W):
    import simd_p1
    if not simd_p1.enabled(): return None
    import gfuse; return gfuse.dcert_gpu(d, P, A, B, XR, W)
