"""Stage B on the CPU (one thread, numba): the same restricted BPPA, roots, statistics,
certificate and repair as bound_fixing.Sparse, on host arrays."""
import math
import numpy as np
import numba as nb


@nb.njit(cache=True, fastmath=False)
def segroot(ptr, oth, c, lu, uu, sus, own, other, T, target, x, E, tol, bad):
    for sg in range(len(ptr) - 1):
        s = ptr[sg]; e = ptr[sg + 1]; t = target[sg]; su = sus[sg]
        if e == s or not (t > 0.) or not (t < su):
            bad[0] += 1; continue
        v0 = x[sg]; base = own[sg] + v0; zmax = -1e300; zmin = 1e300
        for p in range(s, e):
            z = base + other[oth[p]] - T * c[p] - lu[p]
            zmax = max(zmax, z); zmin = min(zmin, z); E[p] = math.exp(min(max(-z, -690.), 690.))
        r = t / su; L = math.log(r) - math.log1p(-r)
        lo = L - zmax; hi = L - zmin; dv = 0.
        if not (dv > lo and dv < hi): dv = 0.5 * (lo + hi)
        it = 0
        while it < 200:
            f = 0.; g = 0.; q = math.exp(min(max(-dv, -690.), 690.))
            for p in range(s, e):
                w = min(q * E[p], 1e300); sgm = 1. / (1. + w); y = uu[p] * sgm
                f += y; g += y * (w * sgm)
            f -= t
            if abs(f) <= tol * t or hi - lo <= 1e-15 * (1. + abs(dv)): break
            if f > 0: hi = dv
            else: lo = dv
            vn = dv - f / g
            if not (vn > lo and vn < hi): vn = 0.5 * (lo + hi)
            if abs(vn - dv) <= 1e-15 * (1. + abs(dv)):
                dv = vn; break
            dv = vn; it += 1
        x[sg] = v0 + dv; bad[1] += it; bad[2] = max(bad[2], it)


@nb.njit(cache=True)
def segsum(ptr, oth, c, lu, uu, own, other, T, out):
    for sg in range(len(ptr) - 1):
        f = 0.; base = own[sg]
        for p in range(ptr[sg], ptr[sg + 1]):
            f += uu[p] / (1. + math.exp(-(base + other[oth[p]] - T * c[p] - lu[p])))
        out[sg] = f


@nb.njit(cache=True)
def segstat(ptr, oth, c, lu, uu, own, other, T, apk, bpk, P, rs, cs, acc):
    cs[:] = 0.; acc[:] = 0.
    for sg in range(len(ptr) - 1):
        f = 0.; base = own[sg]; ai = apk[sg]
        for p in range(ptr[sg], ptr[sg + 1]):
            j = oth[p]; u = uu[p]
            x = u / (1. + math.exp(-(base + other[j] - T * c[p] - lu[p])))
            S = c[p] + ai + bpk[j]; th = max(-S, 0.)
            P[p] = x; f += x; cs[j] += x; acc[0] += c[p] * x; acc[1] += u * th
            c1 = x * max(S, 0.); c2 = (u - x) * th; acc[2] += c1 * c1 + c2 * c2
        rs[sg] = f


@nb.njit(cache=True)
def wrong_gap(C, apk, bpk, a, b, code, cap):
    m, n = C.shape; tot = 0.
    for i in range(m):
        for j in range(n):
            cd = code[i, j]
            if cd == 2: continue
            S = C[i, j] + apk[i] + bpk[j]
            if cd == 0 and S < 0: tot += cap * a[i] * b[j] * (-S)
            elif cd == 1 and S > 0: tot += cap * a[i] * b[j] * S
    return tot


@nb.njit(cache=True)
def classify(C, la, lb, T, apk, bpk, a, b, cap, tau, delta, code):
    m, n = C.shape; lc = math.log(cap)
    for i in range(m):
        for j in range(n):
            S = C[i, j] + apk[i] + bpk[j]
            z = la[i] + lb[j] - T * C[i, j] - (lc + math.log(a[i]) + math.log(b[j]))
            rat = 1. / (1. + math.exp(-z))
            if S > tau and (delta <= 0 or rat < delta): code[i, j] = 0
            elif S < -tau and (delta <= 0 or rat > 1 - delta): code[i, j] = 1
            else: code[i, j] = 2


@nb.njit(cache=True)
def fixed_sums(C, code, a, b, cap, R, K):
    m, n = C.shape; cU = 0.; R[:] = 0.; K[:] = 0.
    for i in range(m):
        for j in range(n):
            if code[i, j] == 1:
                u = cap * a[i] * b[j]; R[i] += u; K[j] += u; cU += u * C[i, j]
    return cU


@nb.njit(cache=True)
def unfix_wrong(C, apk, bpk, code):
    m, n = C.shape; cnt = 0
    for i in range(m):
        for j in range(n):
            cd = code[i, j]
            if cd == 2: continue
            S = C[i, j] + apk[i] + bpk[j]
            if (cd == 0 and S < 0) or (cd == 1 and S > 0):
                code[i, j] = 2; cnt += 1
    return cnt


# the same kernels with a general dense U (U, log U arrays) in place of cap*a*b^T.
@nb.njit(cache=True)
def wrong_gap_dense(C, apk, bpk, U, code):
    m, n = C.shape; tot = 0.
    for i in range(m):
        for j in range(n):
            cd = code[i, j]
            if cd == 2: continue
            S = C[i, j] + apk[i] + bpk[j]
            if cd == 0 and S < 0: tot += U[i, j] * (-S)
            elif cd == 1 and S > 0: tot += U[i, j] * S
    return tot


@nb.njit(cache=True)
def classify_dense(C, la, lb, T, apk, bpk, LU, tau, delta, code):
    m, n = C.shape
    for i in range(m):
        for j in range(n):
            S = C[i, j] + apk[i] + bpk[j]
            z = la[i] + lb[j] - T * C[i, j] - LU[i, j]
            rat = 1. / (1. + math.exp(-z))
            if S > tau and (delta <= 0 or rat < delta): code[i, j] = 0
            elif S < -tau and (delta <= 0 or rat > 1 - delta): code[i, j] = 1
            else: code[i, j] = 2


@nb.njit(cache=True)
def fixed_sums_dense(C, code, U, R, K):
    m, n = C.shape; cU = 0.; R[:] = 0.; K[:] = 0.
    for i in range(m):
        for j in range(n):
            if code[i, j] == 1:
                u = U[i, j]; R[i] += u; K[j] += u; cU += u * C[i, j]
    return cU


class SparseCPU:
    def __init__(self, en, o):
        k = en.k; self.en = en; self.o = o; m, n = k.m, k.n; self.m, self.n = m, n; self.cap = float(k.capacity); self.xp = np
        self.C = np.ascontiguousarray(k.C); self.a = np.asarray(k.a); self.b = np.asarray(k.b)
        self.dense = getattr(k, 'dense_u', False)  # general dense U
        if self.dense: self.U = k.Ud; self.LU = k.lUd
        self.ab = 1 + float(np.linalg.norm(np.concatenate((self.a, self.b))))
        self.T = en.q.T; self.la = en.q.la.copy(); self.lb = en.q.lb.copy()
        self.apk = en.a.copy(); self.bpk = en.b.copy(); self.rho = en.rho
        self.code = np.full((m, n), 2, dtype=np.uint8)
        self.steps = 0; self.sweeps = 0; self.balance_count = 0; self.last_pair = (1., 1.)
    # Building blocks for screening rules (see bound_fixing.ThresholdScreening).
    def reduced_cost(self):
        return self.C + self.apk[:, None] + self.bpk[None, :]
    def ratio(self):
        q = self.la[:, None] + self.lb[None, :] - self.T * self.C
        lu = self.LU if self.dense else math.log(self.cap) + np.log(self.a)[:, None] + np.log(self.b)[None, :]
        return 1. / (1. + np.exp(-(q - lu)))
    def classify(self, tau, delta):
        if self.dense: classify_dense(self.C, self.la, self.lb, self.T, self.apk, self.bpk, self.LU, tau, delta, self.code)
        else: classify(self.C, self.la, self.lb, self.T, self.apk, self.bpk, self.a, self.b, self.cap, tau, delta, self.code)
    def rebuild(self):
        m, n = self.m, self.n; self.R = np.empty(m); self.K = np.empty(n)
        if self.dense: self.cU = fixed_sums_dense(self.C, self.code, self.U, self.R, self.K)
        else: self.cU = fixed_sums(self.C, self.code, self.a, self.b, self.cap, self.R, self.K)
        self.ar = self.a - self.R; self.br = self.b - self.K
        flat = np.flatnonzero(self.code.ravel() == 2)
        i = (flat // n).astype(np.int32); j = (flat % n).astype(np.int32); self.i, self.j = i, j
        self.c = self.C.ravel()[flat]
        if self.dense: self.lu = self.LU.ravel()[flat]; self.u = self.U.ravel()[flat]
        else: self.lu = math.log(self.cap) + np.log(self.a)[i] + np.log(self.b)[j]; self.u = np.exp(self.lu)
        self.rptr = np.searchsorted(i, np.arange(m + 1)).astype(np.int64)
        perm = np.argsort(j.astype(np.int64) * m + i, kind='stable')
        self.ci = i[perm]; self.cj = j[perm]; self.cc = self.c[perm]; self.clu = self.lu[perm]; self.cu = self.u[perm]
        self.cptr = np.searchsorted(self.cj, np.arange(n + 1)).astype(np.int64)
        self.sur = np.bincount(i, weights=self.u, minlength=m); self.suc = np.bincount(j, weights=self.u, minlength=n)
        self.E = np.empty(flat.size); self.P = np.empty(flat.size); self.rs = np.empty(m); self.cs = np.empty(n); self.acc = np.zeros(3)
        self.nF = int(flat.size); self.nfix0 = int((self.code == 0).sum()); self.nfixU = int((self.code == 1).sum())
    def root(self, axis, own, other, T, target, x, bad):
        if axis == 1: segroot(self.rptr, self.j, self.c, self.lu, self.u, self.sur, own, other, T, target, x, self.E, 1e-13, bad)
        else: segroot(self.cptr, self.ci, self.cc, self.clu, self.cu, self.suc, own, other, T, target, x, self.E, 1e-13, bad)
    def rowres(self, own, other, T):
        segsum(self.rptr, self.j, self.c, self.lu, self.u, own, other, T, self.rs)
        return float(np.linalg.norm(self.rs - self.ar)) / self.ab
    def stats(self, own, other, T):
        sc = self.en.objective_scale
        segstat(self.rptr, self.j, self.c, self.lu, self.u, own, other, T, self.apk, self.bpk, self.P, self.rs, self.cs, self.acc)
        h3 = float(self.ar @ self.apk + self.br @ self.bpk); h4 = float(((self.rs - self.ar) ** 2).sum() + ((self.cs - self.br) ** 2).sum())
        pobj = sc * (self.acc[0] + self.cU); dobj = sc * (-h3 - self.acc[1] + self.cU); comp = sc * math.sqrt(self.acc[2])
        return math.sqrt(h4) / self.ab, pobj, dobj, comp
    def step(self, bad):
        rho = self.rho; T1 = self.T + 1 / rho; target = self.o.thetaB * max(self.last_pair)
        from bound_fixing import SOR_ON
        u = -self.apk / rho; w = -self.bpk / rho; sor = self.sor; sor.restart(); W = sor.w
        for it in range(self.o.sweepsB):
            # Optional over-relaxed sweeps (bound_fixing.SOR_ON, young_pr2).
            if SOR_ON: u0 = u.copy()
            self.root(1, self.la, self.lb + w, T1, self.ar, u, bad)
            if SOR_ON: du = W * (u - u0); u = u0 + du; w0 = w.copy()
            self.root(0, self.lb, self.la + u, T1, self.br, w, bad)
            if SOR_ON: dw = W * (w - w0); w = w0 + dw
            res = self.rowres(self.la + u, self.lb + w, T1)
            if SOR_ON: W = sor.update(res, float(np.sqrt((du * du).sum() + (dw * dw).sum())), W)
            if res <= target: break
        self.sweeps += it + 1; self.steps += 1
        self.la += u; self.lb += w; self.T = T1; self.apk = -rho * u; self.bpk = -rho * w
        return self.stats(self.la, self.lb, self.T)
    def adapt(self, ev):
        self.last_pair = (ev['eta_p'], ev['eta_c']); self.balance_count += 1
        if self.balance_count % 5: return
        rp, rd = ev['eta_p'], ev['eta_g']
        if rp > 5 * rd: self.rho *= 1.2
        elif rd > 5 * rp: self.rho /= 1.2
        self.rho = float(np.clip(self.rho, 1e-5, 10.))
    def certify(self, pobj, dobj):
        if self.dense: return self.en.objective_scale * wrong_gap_dense(self.C, self.apk, self.bpk, self.U, self.code)
        return self.en.objective_scale * wrong_gap(self.C, self.apk, self.bpk, self.a, self.b, self.code, self.cap)
    def repair(self):
        return unfix_wrong(self.C, self.apk, self.bpk, self.code)
    def repair_infeasible(self, radius):
        br = (self.ar <= 0) | (self.ar >= self.sur); bc = (self.br <= 0) | (self.br >= self.suc)
        S = self.C + self.apk[:, None] + self.bpk[None, :]
        m = (self.code != 2) & (np.abs(S) <= radius) & (br[:, None] | bc[None, :])
        nw = int(m.sum()); self.code[m] = 2; return nw, int(br.sum()), int(bc.sum())
    def state_point(self):
        n = self.n; sc = self.en.objective_scale
        Pd = np.where(self.code == 1, self.U if self.dense else self.cap * self.a[:, None] * self.b[None, :], 0.)
        Pd.ravel()[self.i.astype(np.int64) * n + self.j] = self.P
        A = self.apk * sc; B = self.bpk * sc
        Z = np.maximum(-(self.C * sc + A[:, None] + B[None, :]), 0.)
        return Pd, A, B, Z


def warmup():
    """Compile the numba kernels before timing (JIT is excluded, as in the protocol)."""
    n = 2; C = np.array([[0., 1.], [1., 0.]]); a = np.full(n, .5); code = np.full((n, n), 2, np.uint8)
    la = np.zeros(n); x = np.zeros(n); bad = np.zeros(3, np.int32); R = np.empty(n); K = np.empty(n)
    ptr = np.array([0, 2, 4], np.int64); oth = np.array([0, 1, 0, 1], np.int32); c = C.ravel().copy()
    lu = np.full(4, math.log(.5)); uu = np.exp(lu); su = np.array([1., 1.]); E = np.empty(4); P = np.empty(4)
    segroot(ptr, oth, c, lu, uu, su, la, la, 0., a, x, E, 1e-13, bad)
    segsum(ptr, oth, c, lu, uu, la, la, 0., x)
    segstat(ptr, oth, c, lu, uu, la, la, 0., la, la, P, x.copy(), x.copy(), np.zeros(3))
    wrong_gap(C, la, la, a, a, code, 2.); classify(C, la, la, 0., la, la, a, a, 2., 1e-3, 1e-2, code)
    fixed_sums(C, code, a, a, 2., R, K); unfix_wrong(C, la, la, code)
    U = np.full((n, n), .5); wrong_gap_dense(C, la, la, U, code); classify_dense(C, la, la, 0., la, la, np.log(U), 1e-3, 1e-2, code)
    fixed_sums_dense(C, code, U, R, K)
