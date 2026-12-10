"""Stage B for capacity OT (finite U = cap*a*b^T, no side rows): bound fixing.

1. Entered from the dense Phase I once eta_max <= SWITCH (1e-5).
2. Screening (class ThresholdScreening; the policy is one replaceable object, SCREENING):
   reduced cost S = C + a + b (C normalised). Fix an entry at 0 if S > TAU and P/U < DELTA,
   at U if S < -TAU and P/U > 1 - DELTA; all other entries form the free set F.
3. The same BPPA continues on F: shared log-domain state (la, lb, T), fixed-U mass moved into
   reduced marginals, inner target THETA_B * max(eta_p, eta_c), at most SWEEPS_B sweeps,
   late-damped gap rule (gamma 1.2 every 5 steps). Optional (SOR_ON, off by default): the
   sweeps over-relaxed with the adaptive rule in SOR.
4. Certificate: one dense FP64 pass adds the gap of wrongly signed fixed entries to the
   restricted gap; it runs when the restricted eta_max <= tol and every CHECK steps. A pass
   <= tol is confirmed by the original-model FP64 evaluator (CERT_EVALUATOR) on the assembled
   point; stage B stops only on that confirmation (a rejection waits `period` steps). Repair:
   wrong entries return to F; a row or column whose reduced marginal is infeasible frees its
   fixed entries with |S| <= 10 TAU.
Fallback (run returns certified=False): no progress (best certified eta_max not halved over
NO_PROGRESS certificate passes), stage-B time above BUDGET times the shared Phase-II estimate
c*m*n (at least BUDGET_FLOOR = 1 s), the solve deadline, or a non-finite iterate.
The caller then hands the assembled point to Phase II.
"""
import math, time
import numpy as np

SWITCH = 1e-5
TAU = 1e-3
DELTA = 1e-2
THETA_B = 0.1
SWEEPS_B = 30
CHECK = 25
NO_PROGRESS = 10
BUDGET = 4.
BUDGET_FLOOR = 1.  # seconds; fixed kernel/index overhead must not trigger the fallback
N_B = 100          # G3: reduced steps without a certificate pass or repair before the fallback
# Certification: a restricted certificate <= tol is confirmed by the benchmark's original-model
# FP64 evaluator (audit.evaluate_original_*) on the assembled point. 'auto' = device evaluator on
# the GPU, host evaluator on the CPU; 'host' forces the FP64 CPU evaluator on both.
CERT_EVALUATOR = 'auto'

cp = None; segroot = segsum = segstat = wrong_k = wrong_dense = None


def raw_allocator(size):
    """Direct device allocation (cudaMalloc) outside the CuPy pool, released when the array is freed."""
    import cupy
    return cupy.cuda.MemoryPointer(cupy.cuda.memory.Memory(size), 0)


classify_k = fixed_k = fixed_cost_k = wrong_count_k = wrong_free_k = near_count_k = near_free_k = pack_k = None
W_MAX = 1.95
SOR_ON = False


class SOR:
    """Adaptive over-relaxation of the stage-B row/column sweeps: u <- u + W (u_root - u), then w likewise at the relaxed u. Within one
    outer step, lambda = ||dx_j|| / ||dx_{j-1}|| (pseudo-residuals); a residual increase halves
    W - 1; otherwise, for 0 < lambda < 1, mu^2 = (lambda + W - 1)^2 / (lambda W^2) and
    W <- max(W, 2 / (1 + sqrt(1 - max of the last 5 mu^2))), W in [1, W_MAX]. W carries over
    between outer steps; the sweep history restarts at each step."""
    def __init__(self): self.w = 1.; self.mu2 = []; self.prev = None
    def update(self, res, d, W):
        if self.prev is not None and self.prev[1] > 0:
            lam = d / self.prev[1]
            if res >= self.prev[0]: self.w = 1. + .5 * (self.w - 1.)
            elif 0 < lam < 1.:
                self.mu2 = (self.mu2 + [min((lam + W - 1.) ** 2 / (lam * W * W), .9999)])[-5:]
                self.w = max(self.w, float(np.clip(2. / (1. + np.sqrt(1. - max(self.mu2))), 1., W_MAX)))
        self.prev = (res, d); return self.w
    def restart(self): self.prev = None


def _kernels():
    global cp, segroot, segsum, segstat, wrong_k
    if segroot is not None:return
    import cupy
    cp = cupy
    SEGROOT = r'''
    // One warp per segment (row of F for axis 1, column for axis 0). With v0 the warm start and
    // E_p = exp(-z_p(v0)), the entry is u_p / (1 + exp(-(v - v0)) E_p): one exp per entry per call,
    // Newton iterations use one division per entry (FP64 exp is the cost on the RTX 3090).
    extern "C" __global__ void segroot(const long long* ptr, const int* oth, const double* c, const double* lu,
        const double* uu, const double* sus, const double* own, const double* other, const double T,
        const double* target, double* x, double* E, const int nseg, const double tol, int* bad) {
      int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
      if (warp >= nseg) return;
      long long s = ptr[warp], e = ptr[warp + 1];
      double t = target[warp], su = sus[warp], v0 = x[warp], base = own[warp] + v0;
      if (e == s || !(t > 0.) || !(t < su)) { if (lane == 0) { atomicAdd(bad, 1); } return; }
      double zmax = -1e300, zmin = 1e300;
      for (long long p = s + lane; p < e; p += 32) {
        double z = base + other[oth[p]] - T * c[p] - lu[p];
        zmax = fmax(zmax, z); zmin = fmin(zmin, z); E[p] = exp(fmin(fmax(-z, -690.), 690.));
      }
      for (int d = 16; d; d >>= 1) {
        zmax = fmax(zmax, __shfl_xor_sync(0xffffffff, zmax, d));
        zmin = fmin(zmin, __shfl_xor_sync(0xffffffff, zmin, d));
      }
      double r = t / su, L = log(r) - log1p(-r);
      double lo = L - zmax, hi = L - zmin, dv = 0.;   // bracket for dv = v - v0
      if (!(dv > lo && dv < hi)) dv = 0.5 * (lo + hi);
      int it;
      for (it = 0; it < 200; it++) {
        double f = 0., g = 0., q = exp(fmin(fmax(-dv, -690.), 690.));
        for (long long p = s + lane; p < e; p += 32) {
          double w = fmin(q * E[p], 1e300), sg = 1. / (1. + w);
          double y = uu[p] * sg; f += y; g += y * (w * sg);
        }
        for (int d = 16; d; d >>= 1) { f += __shfl_xor_sync(0xffffffff, f, d); g += __shfl_xor_sync(0xffffffff, g, d); }
        f -= t;
        if (fabs(f) <= tol * t || hi - lo <= 1e-15 * (1. + fabs(dv))) break;
        if (f > 0) hi = dv; else lo = dv;
        double vn = dv - f / g;
        if (!(vn > lo && vn < hi)) vn = 0.5 * (lo + hi);
        if (fabs(vn - dv) <= 1e-15 * (1. + fabs(dv))) { dv = vn; break; }
        dv = vn;
      }
      if (lane == 0) { x[warp] = v0 + dv; atomicAdd(bad + 1, it); atomicMax(bad + 2, it); }
    }
    '''
    segroot = cp.RawKernel(SEGROOT, 'segroot')
    SEGSTAT = r'''
    __device__ double sgm(double z) { return 1. / (1. + exp(-z)); }
    extern "C" __global__ void segsum(const long long* ptr, const int* oth, const double* c, const double* lu, const double* uu,
        const double* own, const double* other, const double T, double* out, const int nseg) {
      int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
      if (warp >= nseg) return;
      double f = 0., base = own[warp];
      for (long long p = ptr[warp] + lane; p < ptr[warp + 1]; p += 32)
        f += uu[p] * sgm(base + other[oth[p]] - T * c[p] - lu[p]);
      for (int d = 16; d; d >>= 1) f += __shfl_xor_sync(0xffffffff, f, d);
      if (lane == 0) out[warp] = f;
    }
    extern "C" __global__ void segstat(const long long* ptr, const int* oth, const double* c, const double* lu, const double* uu,
        const double* own, const double* other, const double T, const double* apk, const double* bpk,
        double* P, double* rs, double* cs, double* acc, const int nseg) {
      int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
      if (warp >= nseg) return;
      double f = 0., cp_ = 0., uth = 0., cm = 0., base = own[warp], ai = apk[warp];
      for (long long p = ptr[warp] + lane; p < ptr[warp + 1]; p += 32) {
        int j = oth[p]; double u = uu[p];
        double x = u * sgm(base + other[j] - T * c[p] - lu[p]);
        double S = c[p] + ai + bpk[j], th = fmax(-S, 0.);
        P[p] = x; f += x; atomicAdd(cs + j, x); cp_ += c[p] * x; uth += u * th;
        double c1 = x * fmax(S, 0.), c2 = (u - x) * th; cm += c1 * c1 + c2 * c2;
      }
      for (int d = 16; d; d >>= 1) {
        f += __shfl_xor_sync(0xffffffff, f, d); cp_ += __shfl_xor_sync(0xffffffff, cp_, d);
        uth += __shfl_xor_sync(0xffffffff, uth, d); cm += __shfl_xor_sync(0xffffffff, cm, d);
      }
      if (lane == 0) { rs[warp] = f; atomicAdd(acc, cp_); atomicAdd(acc + 1, uth); atomicAdd(acc + 2, cm); }
    }
    '''
    _mod = cp.RawModule(code=SEGSTAT)
    segsum = _mod.get_function('segsum'); segstat = _mod.get_function('segstat')

    # one-pass kernels in place of the dense m x n temporaries of classification, reconstruction and repair.
    # Element operations keep their order and disable FMA contraction (--fmad=false).
    global classify_k, fixed_k, fixed_cost_k, wrong_count_k, wrong_free_k, near_count_k, near_free_k, pack_k
    nofma = ('--fmad=false',)
    classify_k = cp.ElementwiseKernel(
        'float64 C, float64 la, float64 lb, float64 T, float64 apk, float64 bpk, float64 loga, float64 logb, float64 lc, float64 tau, float64 delta',
        'uint8 code', r'''
        double S = (C + apk) + bpk, q = (la + lb) - T * C, lu = (lc + loga) + logb;
        double rat = 1. / (1. + exp(-(q - lu)));
        code = 2;
        if (delta > 0) { if (S > tau && rat < delta) code = 0; else if (S < -tau && rat > 1 - delta) code = 1; }
        else { if (S > tau) code = 0; else if (S < -tau) code = 1; }''', 'classify_rc4', options=nofma)
    # Fixed-at-U masses written into one scratch array; the cp.sum calls then reduce the same
    # contiguous values in the same order (a fused reduction would change the summation order).
    fixed_k = cp.ElementwiseKernel('uint8 code, float64 ai, float64 bj, float64 cap', 'float64 out',
        'out = code == 1 ? cap * ai * bj : 0.', 'fixed_mass_rc4', options=nofma)
    fixed_cost_k = cp.ElementwiseKernel('uint8 code, float64 ai, float64 bj, float64 cap, float64 C', 'float64 out',
        'out = code == 1 ? cap * ai * bj * C : 0.', 'fixed_cost_rc4', options=nofma)
    WRONG = 'double S = (C + apk) + bpk; bool w = (code == 0 && S < 0) || (code == 1 && S > 0);'
    wrong_count_k = cp.ReductionKernel('uint8 code, float64 C, float64 apk, float64 bpk', 'int64 y',
        '(code == 0 && (C + apk) + bpk < 0) || (code == 1 && (C + apk) + bpk > 0) ? 1 : 0', 'a + b', 'y = a', '0', 'wrong_count_rc4', options=nofma)
    wrong_free_k = cp.ElementwiseKernel('float64 C, float64 apk, float64 bpk', 'uint8 code',
        WRONG + ' if (w) code = 2;', 'wrong_free_rc4', options=nofma)
    NEAR = '(code != 2) && (fabs((C + apk) + bpk) <= radius) && (br || bc)'
    near_count_k = cp.ReductionKernel('uint8 code, float64 C, float64 apk, float64 bpk, float64 radius, bool br, bool bc', 'int64 y',
        NEAR + ' ? 1 : 0', 'a + b', 'y = a', '0', 'near_count_rc4', options=nofma)
    near_free_k = cp.ElementwiseKernel('float64 C, float64 apk, float64 bpk, float64 radius, bool br, bool bc', 'uint8 code',
        'if (' + NEAR + ') code = 2;', 'near_free_rc4', options=nofma)
    # Row-wise little-endian bits of code == 1, the layout of the Phase-II packed plan (result.PackedPlan).
    pack_k = cp.ElementwiseKernel('raw uint8 code, int64 n, int64 nb', 'uint8 out', r'''
        long long r = i / nb, k = i % nb; unsigned v = 0;
        for (int t = 0; t < 8; t++) { long long j = 8 * k + t; if (j < n && code[r * n + j] == 1) v |= 1u << t; }
        out = (unsigned char)v;''', 'pack_upper_rc4')

    # dense certificate pass: code 0 = fixed at 0, 1 = fixed at U, 2 = free
    global wrong_dense
    wrong_dense = cp.ReductionKernel(
        'float64 C, float64 ai, float64 bj, float64 U, uint8 code', 'float64 y',
        'code == 2 ? 0. : (code == 0 ? U * fmax(-(C + ai + bj), 0.) : U * fmax(C + ai + bj, 0.))',
        'a + b', 'y = a', '0', 'wrong_gap_dense')
    wrong_k = cp.ReductionKernel(
        'float64 C, float64 ai, float64 bj, float64 a0, float64 b0, uint8 code, float64 cap', 'float64 y',
        'code == 2 ? 0. : (code == 0 ? cap * a0 * b0 * fmax(-(C + ai + bj), 0.) : cap * a0 * b0 * fmax(C + ai + bj, 0.))',
        'a + b', 'y = a', '0', 'wrong_gap')


class Sparse:
    """Restricted BPPA on the free set F (GPU); fixed entries are exact bounds."""
    def __init__(self, en):
        _kernels(); self.en = en; k = en.k; m, n = k.m, k.n; self.m, self.n = m, n; self.cap = float(k.capacity); self.xp = cp
        self.dense = getattr(k, 'dense_u', False)  # general dense U (k.Ud, k.lUd); else U = cap*a*b^T
        self.ab = 1 + float(cp.linalg.norm(cp.concatenate((k.a, k.b))))
        self.code = cp.full((m, n), 2, dtype=cp.uint8)
        self.T = en.q.T; self.la = en.q.la.copy(); self.lb = en.q.lb.copy()
        self.apk = en.a.copy(); self.bpk = en.b.copy(); self.rho = en.rho
        self.history = []; self.steps = 0; self.sweeps = 0; self.newton = 0
        self.balance_count = 0; self.last_pair = (1., 1.); self.bad_events = 0; self.sor = SOR()
    # Building blocks for screening rules (dense, current restricted state).
    def reduced_cost(self):
        k = self.en.k; return k.C + self.apk[:, None] + self.bpk[None, :]
    def ratio(self):
        """P / U of the current log-domain state (free entries; fixed ones are exact bounds)."""
        k = self.en.k
        q = self.la[:, None] + self.lb[None, :] - self.T * k.C
        lu = k.lUd if self.dense else math.log(self.cap) + cp.log(k.a)[:, None] + cp.log(k.b)[None, :]
        return 1. / (1. + cp.exp(-(q - lu)))
    def classify(self, tau, delta):
        """Threshold screening of all entries (writes code; free = 2)."""
        if not self.dense:
            # one pass, no dense temporaries; the same decisions as below.
            k = self.en.k
            classify_k(k.C, self.la[:, None], self.lb[None, :], float(self.T), self.apk[:, None], self.bpk[None, :],
                       cp.log(k.a)[:, None], cp.log(k.b)[None, :], math.log(self.cap), float(tau), float(delta), self.code)
            return
        S = self.reduced_cost(); rat = self.ratio()
        self.code[...] = 2
        if delta > 0:
            self.code[(S > tau) & (rat < delta)] = 0
            self.code[(S < -tau) & (rat > 1 - delta)] = 1
        else:
            self.code[S > tau] = 0; self.code[S < -tau] = 1
        del S, rat
    def rebuild(self):
        if self.dense: return self._rebuild()
        # the m x n scratch, masks and free-set arrays bypass the pool (raw_allocator), so the scratch
        # returns to the device at once instead of pinning a split pool chunk.
        with cp.cuda.using_allocator(raw_allocator): return self._rebuild()
    def _rebuild(self):
        k = self.en.k; m, n = self.m, self.n; code = self.code
        if self.dense:
            Uf = k.Ud; fixU = code == 1
            self.R = cp.sum(cp.where(fixU, Uf, 0.), axis=1); self.K = cp.sum(cp.where(fixU, Uf, 0.), axis=0)
            self.cU = float(cp.sum(cp.where(fixU, Uf * k.C, 0.))); del Uf, fixU
        else:
            # one scratch array instead of U, the masks and the where outputs.
            ai, bj = k.a[:, None], k.b[None, :]; work = cp.empty((m, n))
            fixed_k(code, ai, bj, self.cap, work); self.R = cp.sum(work, axis=1); self.K = cp.sum(work, axis=0)
            fixed_cost_k(code, ai, bj, self.cap, k.C, work); self.cU = float(cp.sum(work)); del work
        self.ar = k.a - self.R; self.br = k.b - self.K
        flat = cp.flatnonzero(code.ravel() == 2)
        i = (flat // n).astype(cp.int32); j = (flat % n).astype(cp.int32)
        self.i, self.j = i, j
        self.c = k.C.ravel()[flat]
        if self.dense: self.lu = k.lUd.ravel()[flat]; self.u = k.Ud.ravel()[flat]
        else:
            self.lu = math.log(self.cap) + cp.log(k.a)[i] + cp.log(k.b)[j]
            self.u = cp.exp(self.lu)
        self.rptr = cp.searchsorted(i, cp.arange(m + 1, dtype=cp.int32)).astype(cp.int64)
        perm = cp.argsort(j.astype(cp.int64) * m + i)
        self.perm = perm; self.ci = i[perm]; self.cj = j[perm]; self.cc = self.c[perm]; self.clu = self.lu[perm]
        self.cptr = cp.searchsorted(self.cj, cp.arange(n + 1, dtype=cp.int32)).astype(cp.int64)
        self.cu = self.u[perm]; self.E = cp.empty(int(flat.size))
        self.sur = cp.bincount(i, weights=self.u, minlength=m); self.suc = cp.bincount(j, weights=self.u, minlength=n)
        self.P = cp.empty(int(flat.size)); self.rs = cp.empty(m); self.cs = cp.empty(n); self.acc = cp.zeros(3)
        self.nF = int(flat.size); self.nfix0 = int(cp.count_nonzero(code == 0)); self.nfixU = m * n - self.nF - self.nfix0
        del flat
    def root(self, axis, own, other, T, target, x, bad):
        # Rows: m segments of F; columns: n segments.
        if axis == 1:
            m = self.m
            segroot(self.grid(m), (256,), (self.rptr, self.j, self.c, self.lu, self.u, self.sur, own, other, np.float64(T), target, x, self.E, np.int32(m), np.float64(1e-13), bad))
        else:
            n = self.n
            segroot(self.grid(n), (256,), (self.cptr, self.ci, self.cc, self.clu, self.cu, self.suc, own, other, np.float64(T), target, x, self.E, np.int32(n), np.float64(1e-13), bad))
    def grid(self, nseg): return ((nseg * 32 + 255) // 256,)
    def rowres(self, own, other, T):
        """Row marginal residual (columns were solved last; their residual is the root tolerance)."""
        segsum(self.grid(self.m), (256,), (self.rptr, self.j, self.c, self.lu, self.u, own, other, np.float64(T), self.rs, np.int32(self.m)))
        return float(cp.linalg.norm(self.rs - self.ar)) / self.ab
    def stats(self, own, other, T):
        """Full restricted statistics at the accepted step: eta_p (rows and columns), gap, complementarity."""
        m = self.m; sc = self.en.objective_scale
        self.cs[...] = 0; self.acc[...] = 0
        segstat(self.grid(m), (256,), (self.rptr, self.j, self.c, self.lu, self.u, own, other, np.float64(T), self.apk, self.bpk,
                                      self.P, self.rs, self.cs, self.acc, np.int32(m)))
        dots = cp.stack((cp.dot(self.ar, self.apk) + cp.dot(self.br, self.bpk),
                         cp.sum((self.rs - self.ar) ** 2) + cp.sum((self.cs - self.br) ** 2)))
        h = cp.asnumpy(cp.concatenate((self.acc, dots)))
        pobj = sc * (h[0] + self.cU); dobj = sc * (-h[3] - h[1] + self.cU); comp = sc * math.sqrt(h[2])
        return math.sqrt(h[4]) / self.ab, pobj, dobj, comp
    def step(self, bad):
        rho = self.rho; T1 = self.T + 1 / rho
        target = THETA_B * max(self.last_pair)
        u = -self.apk / rho; w = -self.bpk / rho; sor = self.sor; sor.restart(); W = sor.w
        for it in range(SWEEPS_B):
            if SOR_ON: u0 = u.copy()
            self.root(1, self.la, self.lb + w, T1, self.ar, u, bad)
            if SOR_ON: du = W * (u - u0); u = u0 + du; w0 = w.copy()
            self.root(0, self.lb, self.la + u, T1, self.br, w, bad)
            if SOR_ON: dw = W * (w - w0); w = w0 + dw
            res = self.rowres(self.la + u, self.lb + w, T1)
            if SOR_ON: W = sor.update(res, float(cp.sqrt(cp.sum(du * du) + cp.sum(dw * dw))), W)
            if res <= target: break
        self.sweeps += it + 1; self.steps += 1
        self.la += u; self.lb += w; self.T = T1; self.apk = -rho * u; self.bpk = -rho * w
        return self.stats(self.la, self.lb, self.T)
    def adapt(self, ev):
        """gap_rho balancing; late damping is active (stage B starts below 1e-6)."""
        self.last_pair = (ev['eta_p'], ev['eta_c']); self.balance_count += 1
        if self.balance_count % 5: return
        rp, rd = ev['eta_p'], ev['eta_g']
        if rp > 5 * rd: self.rho *= 1.2
        elif rd > 5 * rp: self.rho /= 1.2
        self.rho = float(np.clip(self.rho, 1e-5, 10.))
    def certify(self, pobj, dobj):
        """Dense FP64 pass: gap contribution of wrongly signed fixed entries."""
        k = self.en.k; sc = self.en.objective_scale
        if self.dense: extra = sc * float(wrong_dense(k.C, self.apk[:, None], self.bpk[None, :], k.Ud, self.code))
        else: extra = sc * float(wrong_k(k.C, self.apk[:, None], self.bpk[None, :], k.a[:, None], k.b[None, :], self.code, self.cap))
        return extra
    def repair(self):
        k = self.en.k; A, B = self.apk[:, None], self.bpk[None, :]
        nw = int(wrong_count_k(self.code, k.C, A, B)); wrong_free_k(k.C, A, B, self.code)
        return nw
    def repair_infeasible(self, radius):
        """Free the fixed entries with |S| <= radius in rows/columns whose reduced marginal is
        infeasible on F."""
        k = self.en.k
        su_r = cp.bincount(self.i, weights=self.u, minlength=self.m); su_c = cp.bincount(self.j, weights=self.u, minlength=self.n)
        br = (self.ar <= 0) | (self.ar >= su_r); bc = (self.br <= 0) | (self.br >= su_c)
        A, B, r = self.apk[:, None], self.bpk[None, :], float(radius)
        nw = int(near_count_k(self.code, k.C, A, B, r, br[:, None], bc[None, :]))
        near_free_k(k.C, A, B, r, br[:, None], bc[None, :], self.code)
        return nw, int(cp.sum(br)), int(cp.sum(bc))
    def device_point(self):
        """Assembled full point on the device, in audit.device_point's format."""
        k = self.en.k; n = self.n; sc = self.en.objective_scale
        P = cp.where(self.code == 1, k.Ud if self.dense else self.cap * k.a[:, None] * k.b[None, :], 0.)
        P.ravel()[self.i.astype(cp.int64) * n + self.j] = self.P
        A = self.apk * sc; B = self.bpk * sc
        Z = cp.maximum(-(k.C * sc + A[:, None] + B[None, :]), 0.)
        return dict(P=P, z=Z, alpha=A, beta=B, w=[], lambdas=cp.zeros(0))
    def packed_point(self):
        """The assembled point in the Phase-II packed form (fixed-at-U bits plus free entries), host
        arrays; it expands to device_point's P exactly (result.PackedPlan). The original-model evaluator
        recomputes Z = max(-S, 0) itself, so no dense array is formed."""
        k = self.en.k; m, n = self.m, self.n; sc = self.en.objective_scale; nb = (n + 7) // 8
        bits = cp.empty((m, nb), dtype=cp.uint8); pack_k(self.code, np.int64(n), np.int64(nb), bits)
        keys = self.i.astype(cp.int64) * n + self.j
        A = self.apk * sc; B = self.bpk * sc
        return dict(bits=bits.get(), keys=keys.get(), values=self.P.get(), alpha=A.get(), beta=B.get(), w=[], lambdas=np.zeros(0))
    def state_point(self):
        """Assembled full point (host): P, alpha, beta, Z in the package's evaluator convention."""
        k = self.en.k; n = self.n; sc = self.en.objective_scale
        Pd = cp.where(self.code == 1, k.Ud if self.dense else self.cap * k.a[:, None] * k.b[None, :], 0.)
        Pd.ravel()[self.i.astype(cp.int64) * n + self.j] = self.P
        A = k.host(self.apk) * sc; B = k.host(self.bpk) * sc
        Z = np.maximum(-(k.host(k.C) * sc + A[:, None] + B[None, :]), 0.)
        return k.host(Pd), A, B, Z




class ThresholdScreening:
    """Default screening rule. The whole screening policy is this one
    replaceable object, bound_fixing.SCREENING (or run(..., rule=...)):
      switch                          Phase I hands over to stage B at charged eta_max <= switch;
      initial(sp)                     sets sp.code (0 fixed at 0, 1 fixed at U, 2 free) at the switch;
      due(sp, since, eta_r, tol, bad) whether the dense certificate / re-screening runs now
                                      (since = restricted steps since the last pass);
      update(sp, cert, tol)           after a failed certificate: change sp.code and return an event
                                      dict, or None if nothing changed (the driver rebuilds F).
    Building blocks on sp (GPU Sparse / CPU SparseCPU): code, reduced_cost(), ratio(),
    classify(tau, delta), repair() (free wrongly signed fixed entries), repair_infeasible(radius).
    Termination safeguards (safe-screening note, Thm 11 / Remark 12): G1 update() only frees
    entries, i.e. an entry freed by a repair is never fixed again (the driver checks that F does
    not shrink); G2 every repair event frees at least one entry; G3 the driver falls back after
    N_B reduced steps with neither a certificate pass nor a repair. Keep the certificate every
    `period` steps and the repair trigger at a fraction (0.5) of tol."""
    switch = SWITCH; tau = TAU; delta = DELTA; period = CHECK; radius = 10 * TAU
    def initial(self, sp): sp.classify(self.tau, self.delta)
    def due(self, sp, since, eta_r, tol, bad): return bool(bad) or eta_r <= tol or since >= self.period
    def update(self, sp, cert, tol):
        if not (cert['extra'] > 0 and cert['eta_g'] > 0.5 * tol or cert['infeasible']): return None
        nw = sp.repair(); ni = (0, 0, 0)
        if cert['infeasible']:
            ni = sp.repair_infeasible(self.radius)
            # G2: a repair event frees at least one entry; an infeasible reduced row/column
            # always has a fixed entry, so free all of them when none lies within the radius.
            if not ni[0] and ni[1] + ni[2]: ni = sp.repair_infeasible(float('inf'))
        return dict(wrong=nw, infeasible=ni) if nw or ni[0] else None


SCREENING = ThresholdScreening()


def evaluate(pb, point, gpu):
    """Original-model FP64 evaluation of an assembled capacity-OT point (charged)."""
    import audit, dense_u
    device, host = (dense_u.evaluate_device, dense_u.evaluate_host) if dense_u.dense(pb) else (audit.evaluate_original_device, audit.evaluate_original_host)
    if gpu and CERT_EVALUATOR == 'auto': return device(pb, point)
    if gpu: point = {key: (cp.asnumpy(v) if isinstance(v, cp.ndarray) else v) for key, v in point.items()}
    return host(pb, point)


def plan(pb, point):
    """Returned point of a packed stage-B result: the Phase-II return form (result.exact_point)."""
    from result import PackedPlan
    P = PackedPlan(pb.a.copy(), pb.b.copy(), pb.cap_product, point['bits'], point['keys'], point['values'])
    return dict(P=P, alpha=point['alpha'], beta=point['beta'], w=[], lambdas=np.zeros(0))


def dense_host_point(en, point):
    """Expand a packed stage-B result by row block and reconstruct the bound dual."""
    k = en.k; m, n = k.m, k.n; sc = en.objective_scale; Pl = plan(k.pb, point)['P']
    P = np.empty((m, n)); Z = np.empty((m, n)); A, B = point['alpha'], point['beta']
    for s in range(0, m, 512):
        e = min(s + 512, m); P[s:e] = Pl.block(s, e)
        Z[s:e] = np.maximum(-(k.host(k.C[s:e]) * sc + A[s:e, None] + B[None, :]), 0.)
    return dict(P=P, z=Z, alpha=A, beta=B, w=[], lambdas=np.zeros(0))


def prepare_cpu():
    import bound_fixing_cpu
    bound_fixing_cpu.warmup()


def run(en, tol, deadline, budget, rule=None):
    """Stage B from the current dense state of en; returns a dict with 'certified' and 'point'
    (device dict on the GPU, host dict on the CPU). All time is charged by the caller."""
    rule = SCREENING if rule is None else rule
    k = en.k; start = time.monotonic()
    if k.gpu:
        import cupy
        cupy.get_default_memory_pool().free_all_blocks()  # cached Phase-I blocks back to the device
        sp = Sparse(en); xp = cp
    else:
        import bound_fixing_cpu, types
        sp = bound_fixing_cpu.SparseCPU(en, types.SimpleNamespace(thetaB=THETA_B, sweepsB=SWEEPS_B)); xp = np
        sp.sor = SOR()
    rule.initial(sp); sp.rebuild(); k.sync()
    info = dict(build_seconds=time.monotonic() - start, nF=sp.nF, fix0=sp.nfix0, fixU=sp.nfixU, events=[], certificates=0)
    bad = xp.zeros(3, dtype=np.int32); sp.last_pair = en.last_pair
    lastcheck = 0; quiet = 0; best = []; reason = None; certified = False; emax = float('inf')
    evaluation = None; point = None; rejected = -rule.period; info.update(evaluations=0, evaluation_rejects=0)
    if k.gpu and not sp.dense: assemble = sp.packed_point  # packed, no dense device point
    elif k.gpu: assemble = sp.device_point
    else: assemble = lambda: dict(zip(('P', 'alpha', 'beta', 'z'), sp.state_point()), w=[], lambdas=np.zeros(0))
    while True:
        now = time.monotonic()
        if now >= deadline: reason = 'deadline'; break
        if now - start > max(BUDGET * budget, BUDGET_FLOOR): reason = 'time above Phase-II estimate'; break
        bad[...] = 0
        eta_p, pobj, dobj, comp = sp.step(bad)
        eg = abs(pobj - dobj) / (1 + abs(pobj) + abs(dobj)); ec = comp / (1 + abs(pobj) + abs(dobj))
        nb = int(bad[0]); evr = dict(eta_p=eta_p, eta_g=eg, eta_c=ec, eta_max=max(eta_p, eg))
        if not math.isfinite(evr['eta_max']): reason = 'nonfinite'; break
        quiet += 1
        if quiet > N_B: reason = 'no certificate or repair (G3)'; break
        if rule.due(sp, sp.steps - lastcheck, evr['eta_max'], tol, nb):
            lastcheck = sp.steps; quiet = 0; extra = sp.certify(pobj, dobj); dfull = dobj - extra
            egf = abs(pobj - dfull) / (1 + abs(pobj) + abs(dfull)); emax = max(eta_p, egf)
            info['certificates'] += 1; best.append(min(emax, best[-1]) if best else emax)
            if emax <= tol and not nb and sp.steps - rejected >= rule.period:
                point = assemble(); ev = evaluate(k.pb, point, k.gpu); info['evaluations'] += 1
                if ev['eta_max'] <= tol: certified = True; evaluation = ev; break
                rejected = sp.steps; info['evaluation_rejects'] += 1; point = None
            event = rule.update(sp, dict(extra=extra, eta_g=egf, eta_max=emax, eta_p=eta_p, infeasible=nb), tol)
            if event is not None:
                nF = sp.nF; sp.rebuild(); info['events'].append(dict(event, step=sp.steps, nF=sp.nF))
                assert sp.nF > nF, 'screening update must free entries only (G1/G2)'
            if len(best) > NO_PROGRESS and best[-1] > .5 * best[-1 - NO_PROGRESS]: reason = 'no progress'; break
        sp.adapt(evr)
    k.sync()
    if point is None: point = assemble()
    info.update(seconds=time.monotonic() - start, steps=sp.steps, sweeps=sp.sweeps, nF_final=sp.nF,
                certified_eta_max=emax, best_certified=best[-1] if best else None, fallback_reason=reason)
    del sp
    return dict(certified=certified, point=point, info=info, evaluation=evaluation)
