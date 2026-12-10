"""Capacity transport with general finite upper bounds.

Input: with_upper(pb, U) (or solve(..., upper=U)) returns a copy of pb carrying U.
  * U equal to c*a*b^T (up to 4 ulp per entry) sets pb.cap_product = c: the product route (Q-form, mixed kernel and bound fixing).
  * Any other finite positive U is stored as pb.cap_dense (m x n, FP64) and takes this route.
  Infinite entries (no bound) and zero bounds are not supported on the capacity route.
Dense route (P = U o sigmoid(q - log U), q = la + lb - T*C): U and log U are stored once (device or host); every product expression
cap*a_i*b_j becomes U_ij.
  * Phase I: the frozen bounded roots on dense U (CPU: cpu/cpu_roots, FP64 C++); GPU: one
    FP64 root kernel per row/column (implicit q, U, log U), and a mixed-precision variant
    (FP32 sigmoid, FP64 sums) used above phase1.MIXED_FLOOR, as on the product route.
  * Statistics: observe() gives the cheap.observe / fused.observe dictionaries.
  * Stage B (bound_fixing*): fixed-U mass and per-entry bounds read U; certificate and repair
    unchanged.
  * Evaluation: evaluate_device / evaluate_host, the original-model FP64 evaluation of
    audit.evaluate_original_* with U read from pb.cap_dense.
  No Phase II (column generation) exists for dense U: an uncertified stage B returns its point
  with status 'uncertified_dense_U'.
"""
import copy, math, time, types
import numpy as np

ULP = 4 * np.finfo(float).eps


def dense(pb):
    return getattr(pb, 'cap_dense', None) is not None


def product_factor(pb, U):
    """(c, max relative deviation of U from c*a*b^T). c is the candidate (U_00/(a_0 b_0), its neighbours
    and roundings) that reproduces U exactly with the kernel's expression c*a_i*b_j, else the closest."""
    c0 = float(U[0, 0] / (pb.a[0] * pb.b[0]))
    best = None
    for c in [c0, np.nextafter(c0, np.inf), np.nextafter(c0, -np.inf)] + [round(c0, k) for k in (15, 12, 9, 6)]:
        c = float(c); dev = float(np.max(np.abs(U - c * pb.a[:, None] * pb.b) / U))
        if best is None or dev < best[1]: best = (c, dev)
        if dev == 0.: break
    return best


def with_upper(pb, U, detect_product=True):
    """Copy of the capacity-OT problem pb (no side rows, no other bounds) with upper bound U.
    detect_product=False keeps a product-form U on the dense route (tests of the dense route only)."""
    U = np.asarray(U, dtype=np.float64); m, n = pb.shape
    if U.shape != (m, n): raise ValueError('U must have shape %s' % ((m, n),))
    if pb.rows or len(pb.cap_u) or pb.cap_product or dense(pb):
        raise ValueError('A dense U requires capacity OT without side rows or other bounds')
    if not np.isfinite(U).all():
        raise ValueError('Infinite or NaN bounds are not supported on the capacity route')
    if not U.min() > 0: raise ValueError('Bounds must be positive (zero bounds are not supported)')
    q = copy.copy(pb); q.manifest = dict(pb.manifest); q.cap_dense = None
    c, deviation = product_factor(pb, U)
    if detect_product and deviation <= ULP:
        q.cap_product = c; q.manifest.update(upper_form='product c*a*b^T', upper_c=c, upper_max_relative_deviation=deviation)
    else:
        if np.any(U.sum(1) <= pb.a) or np.any(U.sum(0) <= pb.b):
            raise ValueError('Row and column sums of U must exceed the marginals')
        q.cap_dense = np.ascontiguousarray(U); q.manifest.update(upper_form='dense')
    return q.validate()


# ---------------------------------------------------------------- Phase I kernels
_ROOT = r'''
// One block (256 threads) per row (axis 1) or column (axis 0). z_p = own_i + other_p - T*C - log U at
// the warm start h = hint_i; with E_p = exp(-(z_p + h)) the entry is U_p / (1 + exp(-dv) E_p), dv = v - h.
extern "C" __global__ void droot(const double* C, const double* LU, const double* UU,
  const double* own, const double* oth, const double T, const int axis, const int n, const int nin,
  const double* target, const double* usum, const double* hint, const double tol, double* answer, int* failed) {
  int i = blockIdx.x, t = threadIdx.x; REAL E[MAXITEMS]; double u[MAXITEMS];
  __shared__ double buf[2][256]; __shared__ double dv, lo, hi; __shared__ int done;
  double h = hint[i], base = own[i] + h, zmax = -1e300, zmin = 1e300; int cnt = 0;
  for (int j = t; j < nin; j += 256) {
    long long p = axis == 1 ? (long long)i * n + j : (long long)j * n + i;
    double z = base + oth[j] - T * C[p] - LU[p];
    zmax = fmax(zmax, z); zmin = fmin(zmin, z);
    E[cnt] = (REAL)exp(fmin(fmax(-z, -CLIP), CLIP)); u[cnt] = UU[p]; cnt++;
  }
  buf[0][t] = zmax; buf[1][t] = zmin; __syncthreads();
  for (int d = 128; d; d >>= 1) { if (t < d) { buf[0][t] = fmax(buf[0][t], buf[0][t + d]); buf[1][t] = fmin(buf[1][t], buf[1][t + d]); } __syncthreads(); }
  if (!t) {
    double r = target[i] / usum[i], L = log(r) - log1p(-r);
    lo = L - buf[0][0]; hi = L - buf[1][0]; dv = 0.; if (!(dv > lo && dv < hi)) dv = .5 * (lo + hi); done = 0;
  }
  __syncthreads();
  for (int it = 0; it < ITMAX; it++) {
    REAL q = (REAL)exp(fmin(fmax(-dv, -CLIP), CLIP)); double S = 0., D = 0.;
    for (int k = 0; k < cnt; k++) {
      REAL w = fmin(q * E[k], (REAL)WMAX), sg = (REAL)1 / ((REAL)1 + w); double y = u[k] * (double)sg;
      S += y; D += y * (double)(w * sg);
    }
    __syncthreads(); buf[0][t] = S; buf[1][t] = D; __syncthreads();
    for (int d = 128; d; d >>= 1) { if (t < d) { buf[0][t] += buf[0][t + d]; buf[1][t] += buf[1][t + d]; } __syncthreads(); }
    if (!t) {
      double f = buf[0][0] - target[i];
      if (fabs(f) <= tol * target[i] || hi - lo <= 1e-15 * (1. + fabs(dv))) done = 1;
      else {
        if (f < 0) lo = dv; if (f > 0) hi = dv;
        double trial = dv - f / fmax(buf[1][0], 1e-300);
        dv = trial > lo && trial < hi && isfinite(trial) && it % 3 != 2 ? trial : .5 * (lo + hi);
      }
    }
    __syncthreads(); if (done) break;
  }
  if (!t) { answer[i] = h + dv; if (!done) atomicMax(failed, 1); }
}
'''
_roots = {}


def _root_kernel(nin, mixed):
    import cupy as cp
    key = ((nin + 255) // 256, mixed)
    if key not in _roots:
        real, clip, itmax, wmax = ('float', '80.', '120', '1e30') if mixed else ('double', '690.', '180', '1e300')
        src = (_ROOT.replace('MAXITEMS', str(key[0])).replace('REAL', real).replace('CLIP', clip)
               .replace('ITMAX', itmax).replace('WMAX', wmax))
        _roots[key] = cp.RawKernel(src, 'droot', options=('--std=c++11',))
    return _roots[key]


def _device_project(k, state, target, axis, initial, deadline, mixed):
    import cupy as cp
    if time.monotonic() >= deadline: raise TimeoutError('Dense-U projection deadline')
    assert state.anchor is None and not state.sw
    size = k.m if axis == 1 else k.n; nin = k.n if axis == 1 else k.m
    own, oth = (state.la, state.lb) if axis == 1 else (state.lb, state.la)
    usum = k.Urow if axis == 1 else k.Ucol; answer = cp.empty(size); failed = cp.zeros(1, dtype=cp.int32)
    _root_kernel(nin, mixed)((size,), (256,), (k.C, k.lUd, k.Ud, cp.ascontiguousarray(own, dtype=cp.float64),
        cp.ascontiguousarray(oth, dtype=cp.float64), np.float64(state.T), np.int32(axis), np.int32(k.n), np.int32(nin),
        cp.ascontiguousarray(target, dtype=cp.float64), usum, cp.ascontiguousarray(initial, dtype=cp.float64),
        np.float64(1e-7 if mixed else k.root_tol), answer, failed))
    if mixed: k.fp32_failed30 = failed if not hasattr(k, 'fp32_failed30') else cp.maximum(k.fp32_failed30, failed)
    else: k.root_failed = failed if not hasattr(k, 'root_failed') else cp.maximum(k.root_failed, failed)
    return answer


def mixed_project(k, state, target, axis, initial, deadline):
    return _device_project(k, state, target, axis, initial, deadline, True)


def install(en):
    """Dense-U overrides on the M4Prime engine en (pb.cap_dense set; no side rows)."""
    from vector import State
    k = en.k; xp = k.xp; pb = k.pb
    k.Ud = xp.asarray(pb.cap_dense); k.lUd = xp.log(k.Ud)
    k.Urow = k.Ud.sum(1); k.Ucol = k.Ud.sum(0); k.Unorm = float(xp.linalg.norm(k.Ud))
    k.finite = True; k.capacity = float('nan'); k.dense_u = True  # no product expression may be evaluated
    # Initial state: P0 = U o sigmoid(log(a b^T) - log1p(-1/sum U) - log U); for U = c a b^T this is a b^T.
    total = float(xp.sum(k.Ud))
    en.q = State(xp.log(k.a) - np.log1p(-1 / total), xp.log(k.b), [])

    def recover(self, q, rs, cs):
        return self.Ud[rs, cs] * self.expit(q - self.lUd[rs, cs])

    def project(self, state, target, axis, initial, deadline):
        if self.gpu: return _device_project(self, state, target, axis, initial, deadline, False)
        # The frozen CPU bounded root (cpu.project -> cpu_roots, FP64) on dense U blocks.
        from cpu import project as cpu_project
        size = self.m if axis == 1 else self.n; answer = np.empty(size)
        for s in range(0, size, self.block):
            if time.monotonic() >= deadline: raise TimeoutError('Vector marginal deadline')
            e = min(size, s + self.block); rs = slice(s, e) if axis == 1 else slice(None); cs = slice(None) if axis == 1 else slice(s, e)
            q = self.qblock(state, rs, cs) - self.lUd[rs, cs]
            answer[s:e] = cpu_project(self, q, self.Ud[rs, cs], target[s:e], initial[s:e], axis, deadline)
        return answer

    k.recover = types.MethodType(recover, k); k.project = types.MethodType(project, k)
    if k.gpu: k.mixed_project = mixed_project
    return True


# ---------------------------------------------------------------- statistics
_KKT = r'''
extern "C" __global__ void dkkt(const double* C, const double* UU, const double* LU, const double* la, const double* lb,
  const double T, const double* aa, const double* bb, const double scale, const int full, const int n, double* col, double* out) {
  int i = blockIdx.x, t = threadIdx.x;
  double v[12] = {0, 0, 0, 0, 0, 0, 0, 0, 1.e300, 0, 0, 0};
  for (int j = t; j < n; j += 256) {
    long long k = (long long)i * n + j; double U = UU[k], x = la[i] + lb[j] - T * C[k] - LU[k];
    double e = exp(-fabs(x)), P = U * (x >= 0 ? 1 / (1 + e) : e / (1 + e));
    double raw = scale * (C[k] + aa[i] + bb[j]), Z = fmax(-raw, 0.), S = raw + Z, ps = P * S, uz = (P - U) * Z;
    v[0] += P; v[1] += scale * P * C[k]; v[2] += U * Z; v[3] += ps * ps + uz * uz; v[4] += P * P;
    v[5] += fmin(P, 0.) * fmin(P, 0.); v[6] += fmax(P - U, 0.) * fmax(P - U, 0.);
    if (full) { v[7] += fmin(S, 0.) * fmin(S, 0.); v[8] = fmin(v[8], S); } else { v[8] = 0.; }
    v[9] = fmax(v[9], fmax(fabs(ps), fabs(uz))); v[11] = fmax(v[11], fmax(-raw, 0.)); atomicAdd(col + j, P);
  }
  __shared__ double s[12][256];
  for (int h = 0; h < 12; h++) s[h][t] = v[h]; __syncthreads();
  for (int d = 128; d; d /= 2) { if (t < d) for (int h = 0; h < 12; h++) {
    if (h == 8) s[h][t] = fmin(s[h][t], s[h][t + d]);
    else if (h == 9 || h == 11) s[h][t] = fmax(s[h][t], s[h][t + d]);
    else s[h][t] += s[h][t + d];
  } __syncthreads(); }
  if (!t) for (int h = 0; h < 12; h++) out[(long long)i * 12 + h] = s[h][0];
}
'''
_kkt = None
_kkt_cpu = None


def _cpu_kernel():
    global _kkt_cpu
    if _kkt_cpu is None:
        import numba as nb

        @nb.njit(cache=True)
        def dkkt(C, U, LU, la, lb, T, aa, bb, scale, full, col, out):
            m, n = C.shape; col[:] = 0.
            for i in range(m):
                v0 = v1 = v2 = v3 = v4 = v5 = v6 = v7 = v9 = v11 = 0.; v8 = 1e300 if full else 0.
                for j in range(n):
                    u = U[i, j]; c = C[i, j]; x = la[i] + lb[j] - T * c - LU[i, j]
                    e = math.exp(-abs(x)); P = u * (1 / (1 + e) if x >= 0 else e / (1 + e))
                    raw = scale * (c + aa[i] + bb[j]); Z = max(-raw, 0.); S = raw + Z; ps = P * S; uz = (P - u) * Z
                    v0 += P; v1 += scale * P * c; v2 += u * Z; v3 += ps * ps + uz * uz; v4 += P * P
                    v5 += min(P, 0.) ** 2; v6 += max(P - u, 0.) ** 2
                    if full:
                        v7 += min(S, 0.) ** 2; v8 = min(v8, S)
                    v9 = max(v9, max(abs(ps), abs(uz))); v11 = max(v11, max(-raw, 0.)); col[j] += P
                out[i, 0] = v0; out[i, 1] = v1; out[i, 2] = v2; out[i, 3] = v3; out[i, 4] = v4; out[i, 5] = v5
                out[i, 6] = v6; out[i, 7] = v7; out[i, 8] = v8; out[i, 9] = v9; out[i, 10] = 0.; out[i, 11] = v11
        _kkt_cpu = dkkt
    return _kkt_cpu


def warmup():
    """Compile the CPU statistics kernel before timing (JIT excluded, as for stage B)."""
    z = np.zeros((2, 2)); v = np.zeros(2)
    _cpu_kernel()(z, z + 1., z, v, v, 0., v, v, 1., True, v.copy(), np.empty((2, 12)))


def warmup_gpu(pb):
    """Compile the dense-U device kernels for this shape before timing (as the CPU JIT warmup)."""
    global _kkt
    import cupy as cp
    import bound_fixing
    m, n = pb.shape
    for nin in {m, n}:
        for mixed in (False, True): _root_kernel(nin, mixed).compile()
    if _kkt is None: _kkt = cp.RawKernel(_KKT, 'dkkt', options=('--std=c++11',))
    _kkt.compile(); bound_fixing._kernels()
    z = cp.zeros((2, 2)); bound_fixing.wrong_dense(z, z[:, :1], z[:1], z + 1., cp.zeros((2, 2), dtype=cp.uint8))
    cp.cuda.get_current_stream().synchronize()


def observe(en, reference=None, full=False):
    """cheap.observe (full=False) / fused.observe (full=True) statistics on the dense route."""
    global _kkt
    k = en.k; scale = en.objective_scale; st = en.q
    assert st.anchor is None and not st.sw
    if k.gpu:
        import cupy as xp
        if _kkt is None: _kkt = xp.RawKernel(_KKT, 'dkkt', options=('--std=c++11',))
    else: xp = np
    if hasattr(k, 'root_failed'): assert int(k.root_failed[0]) == 0, 'Device bounded root failed'
    if not hasattr(en, '_dkkt'):
        en._dkkt = (xp.empty((k.m, 12)), xp.zeros(k.n)); en._cost_norm23 = float(xp.linalg.norm(k.C)) * scale
    stats, col = en._dkkt
    if k.gpu:
        col.fill(0)
        _kkt((k.m,), (256,), (k.C, k.Ud, k.lUd, xp.ascontiguousarray(st.la), xp.ascontiguousarray(st.lb), np.float64(st.T),
                              xp.ascontiguousarray(en.a), xp.ascontiguousarray(en.b), np.float64(scale), np.int32(full), np.int32(k.n), col, stats))
    else:
        _cpu_kernel()(k.C, k.Ud, k.lUd, np.ascontiguousarray(st.la), np.ascontiguousarray(st.lb), float(st.T),
                      np.ascontiguousarray(en.a), np.ascontiguousarray(en.b), float(scale), bool(full), col, stats)
    rm = xp.concatenate((stats[:, 0] - k.a, col - k.b)); rhs = xp.concatenate((k.a, k.b))
    em = xp.linalg.norm(rm) / (1 + xp.linalg.norm(rhs))
    sums = stats.sum(0); dobj = -scale * (k.a @ en.a + k.b @ en.b) - sums[2]
    ec = xp.sqrt(sums[6]) / (1 + k.Unorm)
    ep = xp.maximum(xp.maximum(em, 0.), xp.maximum(ec, xp.sqrt(sums[5]) / (1 + xp.sqrt(sums[4]))))
    ed = xp.sqrt(sums[7]) / (1 + en._cost_norm23)
    po = sums[1]; eg = xp.abs(po - dobj) / (1 + xp.abs(po) + xp.abs(dobj))
    values = dict(pobj=po, dobj=dobj, eta_p=ep, eta_d=ed, eta_g=eg, eta_max=xp.maximum(ep, xp.maximum(ed, eg)), eta_marg=em,
        eta_cap=ec, eta_side=xp.asarray(0.), min_full_reduced_cost=stats[:, 8].min(), dual_sign_violation=xp.asarray(0.),
        complementarity_l2=xp.sqrt(sums[3]), complementarity_max=stats[:, 9].max(), primal_marginal_violation_linf=xp.abs(rm).max(),
        primal_side_violation_linf=xp.asarray(0.))
    numbers = k.host(xp.stack([xp.asarray(v) for v in values.values()]))
    result = dict(zip(values, map(float, numbers)))
    result['relative_objective_error'] = None if reference is None else abs(result['pobj'] - reference) / max(abs(reference), 1e-12)
    en._dual_bound23 = dobj
    return result


# ---------------------------------------------------------------- points and evaluation
def device_point(pb, en):
    """audit.device_point for the dense route (P from the engine, canonical Z = max(-S, 0))."""
    import cupy as cp
    from audit import cost_function
    m, n = pb.shape; k = en.k; P = cp.empty(pb.shape); Z = cp.empty(pb.shape)
    a = en.a * en.objective_scale; b = en.b * en.objective_scale; C = cost_function(pb.cost)
    for s in range(0, m, 128):
        e = min(s + 128, m); rs = slice(s, e)
        P[rs] = k.recover(k.qblock(en.q, rs, slice(None)), rs, slice(None))
        Z[rs] = cp.maximum(-(C(s, e) + a[rs, None] + b), 0)
    return dict(P=P, z=Z, alpha=a, beta=b, w=[], lambdas=cp.zeros(0))


def evaluate_device(pb, point, reference=None, tol=1e-9, rows=512):
    """audit.evaluate_original_device with U = pb.cap_dense (dense P only)."""
    import cupy as cp
    from audit import cost_function, _finish
    assert dense(pb) and not pb.rows
    m, n = pb.shape
    alpha = np.asarray(point['alpha'] if not isinstance(point['alpha'], cp.ndarray) else cp.asnumpy(point['alpha']), np.float64)
    beta = np.asarray(point['beta'] if not isinstance(point['beta'], cp.ndarray) else cp.asnumpy(point['beta']), np.float64)
    assert alpha.shape == (m,) and beta.shape == (n,) and np.isfinite(alpha).all() and np.isfinite(beta).all()
    da, db = cp.asarray(alpha), cp.asarray(beta); C = cost_function(pb.cost)
    row = cp.zeros(m); col = cp.zeros(n); sums = cp.zeros(10); mini = cp.asarray(cp.inf); compmax = cp.asarray(0.); counts = cp.zeros(3, dtype=cp.int64)
    for s in range(0, m, rows):
        e = min(s + rows, m); U = cp.asarray(pb.cap_dense[s:e]); P = cp.asarray(point['P'][s:e], dtype=cp.float64)
        cost = C(s, e); raw = cost + da[s:e, None] + db; Z = cp.maximum(-raw, 0.)
        S = raw + Z; res = P - U; row[s:e] = P.sum(1); col += P.sum(0); ps = P * S; zr = Z * res
        sums += cp.stack([(cost * P).sum(), (U * Z).sum(), (cost * cost).sum(), (P * P).sum(), (U * U).sum(), (cp.minimum(P, 0) ** 2).sum(),
            (cp.minimum(S, 0) ** 2).sum(), (cp.minimum(Z, 0) ** 2).sum(), (cp.maximum(res, 0) ** 2).sum(), (ps * ps).sum() + (zr * zr).sum()])
        mini = cp.minimum(mini, S.min()); compmax = cp.maximum(compmax, cp.maximum(cp.abs(ps).max(), cp.abs(zr).max()))
        counts += cp.stack([cp.count_nonzero(cp.abs(res) <= tol), cp.count_nonzero(Z > tol), cp.count_nonzero(cp.abs(P / U - 1) <= 1e-7)])
        assert bool(cp.isfinite(P).all())
    host = cp.asnumpy(sums); rowh = cp.asnumpy(row); colh = cp.asnumpy(col)
    sums = dict(zip(('pobj', 'uz', 'c2', 'p2', 'u2', 'neg2', 'sneg2', 'sign2', 'cap2', 'comp2'), map(float, host)))
    sat, pos, relative = map(int, cp.asnumpy(counts))
    return _finish(pb, dict(alpha=alpha, beta=beta, w=[]), sums, rowh, colh, [], float(mini), float(compmax), sat, pos, relative, tol, reference,
        'original-model FP64 evaluation on the device, dense U (Theta = max(-S,0) on all entries)')


def evaluate_host(pb, point, reference=None, tol=1e-9):
    """audit.evaluate_original_host with U = pb.cap_dense (dense P only)."""
    from audit import _finish
    assert dense(pb) and not pb.rows
    m, n = pb.shape; alpha = np.asarray(point['alpha'], np.float64); beta = np.asarray(point['beta'], np.float64)
    assert alpha.shape == (m,) and beta.shape == (n,) and np.isfinite(alpha).all() and np.isfinite(beta).all()
    row = np.zeros(m); col = np.zeros(n)
    sums = dict(pobj=0., uz=0., c2=0., p2=0., u2=0., neg2=0., sneg2=0., sign2=0., cap2=0., comp2=0.)
    mini = np.inf; compmax = 0.; sat = pos = relative = 0
    for s in range(0, m, 128):
        e = min(s + 128, m); U = pb.cap_dense[s:e]; P = np.asarray(point['P'][s:e], dtype=np.float64)
        C = pb.cost.block(s, e); raw = C + alpha[s:e, None] + beta[None, :]; Z = np.maximum(-raw, 0.0)
        assert np.isfinite(P).all() and np.isfinite(Z).all()
        S = raw + Z; res = P - U; row[s:e] = P.sum(1); col += P.sum(0)
        vals = dict(pobj=np.sum(C * P), uz=np.sum(U * Z), c2=np.sum(C * C), p2=np.sum(P * P), u2=np.sum(U * U),
                    neg2=np.sum(np.minimum(P, 0) ** 2), sneg2=np.sum(np.minimum(S, 0) ** 2),
                    sign2=np.sum(np.minimum(Z, 0) ** 2), cap2=np.sum(np.maximum(res, 0) ** 2),
                    comp2=np.sum((P * S) ** 2) + np.sum((Z * res) ** 2))
        for key, v in vals.items(): sums[key] += float(v)
        mini = min(mini, float(S.min())); compmax = max(compmax, float(np.abs(P * S).max()), float(np.abs(Z * res).max()))
        sat += int(np.count_nonzero(np.abs(res) <= tol)); pos += int(np.count_nonzero(Z > tol))
        relative += int(np.count_nonzero(np.abs(P / U - 1) <= 1e-7))
    return _finish(pb, dict(alpha=alpha, beta=beta, w=[]), sums, row, col, [], mini, compmax, sat, pos, relative, tol, reference,
        'original-model FP64 evaluation, dense U, one pass (Theta = max(-S,0) on all entries)')
