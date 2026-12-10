"""Grid version of the early steps for plain OT with the squared Euclidean cost on two equal L x L grids.

C_(x,y),(u,v) = D_xu + D_yv with D_pq = f (p - q)^2 h^2 (h grid spacing, f = multiplier / scale), so for the state
(la, lb, T) the plan P = exp(la_i + lb_j - T C_ij) is diag(e^la) (K (x) K) diag(e^lb) with K = exp(-T D).
Every row / column log-sum-exp is the exact FP64 two-pass separable contraction of vendor/grid/kernels.py
(O(L^3) instead of O(L^4); per-line maxima by the O(L) distance transform, so no truncation and no underflow).
The step is the M4 step of phase1.M4 (row projection, then column projection, up to 10 sweeps, same inner target,
same warm start a = alpha / rho, b = beta / rho); the statistics are the separable route's (balance_stats, route
'separable'): eta_p, eta_g exact, eta_d by the exact sorted-prefix negative-slack norm, complementarity by mode 2.
The kernel is used with l1 coefficient t1 = 0, the cost on the quadratic channel (t2 = T f), and its D1 matrix set
to the one-coordinate cost D, so that the separable-route statistics (which read the cost from D1) are unchanged.
Off by default; `--grid2d` (run.py, lcot2d.py) switches it on (BIPPA-2D)."""
import time
import numpy as np
from phase1 import GridM4
from kernels import GridKernel


ENABLED = False   # set by --grid2d


def enabled():
    return ENABLED


def grid_of(pb):
    """(L, h, f, ia, ib) when pb is plain OT with the sqeuclidean cost on two equal full L x L grids, else None.
    ia[i] is the grid index (x * L + y) of source point i (ib likewise)."""
    if pb.cap_product or pb.rows or pb.cost.kind != 'sqeuclidean': return None
    m, n = len(pb.a), len(pb.b); L = int(round(np.sqrt(m)))
    if L * L != m or m != n or L < 4: return None
    X = np.asarray(pb.cost.data['x'], float); Y = np.asarray(pb.cost.data['y'], float)
    if X.shape != (m, 2) or Y.shape != (n, 2): return None
    o = X.min(0)
    if not np.array_equal(o, Y.min(0)): return None
    span = X.max(0) - o
    if span[0] <= 0 or span[0] != span[1] or not np.array_equal(span, Y.max(0) - o): return None
    h = span[0] / (L - 1); ids = []
    for Z in (X, Y):
        ij = np.rint((Z - o) / h).astype(np.int64)
        if np.max(np.abs(Z - o - ij * h)) > 1e-12 * max(1., span[0]): return None
        idx = ij[:, 0] * L + ij[:, 1]
        if ij.min() < 0 or ij.max() >= L or not np.array_equal(np.sort(idx), np.arange(L * L)): return None
        ids.append(idx)
    if not (np.all(pb.a > 0) and np.all(pb.b > 0)): return None
    f = float(pb.cost.data.get('multiplier', 1.)) / float(pb.cost.scale)
    return L, float(h), f, ids[0], ids[1]


class GridOT(GridM4):
    ot_grid = True

    def __init__(self, pb, gpu, g):
        L, h, f, ia, ib = g
        a = np.empty(L * L); b = np.empty(L * L); a[ia] = pb.a; b[ib] = pb.b
        super(GridM4, self).__init__(a, b, L, 0., gpu)   # no side row: skip the slack side root of GridM4
        k = GridKernel(L, h, gpu); xp = k.xp
        k.D1 = k.D2 * f                              # one-coordinate cost D (read by the separable statistics)
        self.k = k; self.f = f; self.h = h; self.ia, self.ib = ia, ib
        self.a = xp.asarray(a).reshape(L, L); self.b = xp.asarray(b).reshape(L, L)
        self.la = xp.log(self.a); self.lb = xp.log(self.b); self.t1 = 0.; self.t2 = 0.
        self.alpha = xp.zeros_like(self.a); self.beta = xp.zeros_like(self.b); self.w = 0.; self.z = 0.
        self.rhs = 0.; self.scale = 1.
        D = k.host(k.D1); self.cost_norm = float(np.sqrt(2 * L * L * np.sum(D * D) + 2 * np.sum(D) ** 2))
        self.ident = bool(np.array_equal(ia, np.arange(L * L)) and np.array_equal(ib, np.arange(L * L)))

    def stats(self, la=None, lb=None, t1=None, t2=None):
        la = self.la if la is None else la; lb = self.lb if lb is None else lb; t2 = self.t2 if t2 is None else t2
        xp = self.k.xp; row = self.k.apply(lb, 0., t2, 1); col = self.k.apply(la, 0., t2)[0]
        r = xp.exp(la + row[0]); c = xp.exp(lb + col)
        return r, c, float(xp.sum(r * row[1])), 0., 0.

    def step(self, deadline, fixed_sweeps=None):
        xp = self.k.xp; rho = self.eps; t2 = self.t2 + self.f / rho
        aa, bb = self.alpha / rho, self.beta / rho; target = self.cfg['theta'] * max(self.last_pair)
        la_a = xp.log(self.a); lb_b = xp.log(self.b); nrm = 1 + float(xp.sqrt(xp.sum(self.a ** 2) + xp.sum(self.b ** 2)))
        for i in range(10):
            if time.monotonic() >= deadline: raise TimeoutError('grid OT X deadline')
            la = la_a - self.k.apply(self.lb - bb, 0., t2)[0]; aa = self.la - la
            lb = lb_b - self.k.apply(la, 0., t2)[0]; bb = self.lb - lb
            r, c, _, _, _ = self.stats(la, lb, 0., t2)
            residual = float(xp.sqrt(xp.sum((r - self.a) ** 2) + xp.sum((c - self.b) ** 2))) / nrm
            if residual <= target: break
        self.la, self.lb, self.t2 = la, lb, t2
        self.alpha, self.beta = rho * aa, rho * bb; self.it += 1; self.inner_cap = 10
        self.meta = dict(sweeps=i + 1, r_inner=residual, inner_target=target, K_max=10, precision='FP64 grid OT')
        self.screen = dict(eta_p=residual, eta_g=0.)
        self.k.sync()

    def point(self, pb=None):
        """Dense plan in the input order (host), duals in input order."""
        xp = self.k.xp; L = self.L; h = self.k.host
        la = h(self.la); lb = h(self.lb); D = h(self.k.D2) * self.t2      # t2 D2 = T D
        P = np.empty((L * L, L * L))
        for x in range(L):
            Q = la[x][:, None, None] + (lb - D[x][:, None])[None, :, :] - D[:, None, :]
            np.exp(Q, out=Q); P[x * L:(x + 1) * L] = Q.reshape(L, L * L)
        al = h(self.alpha).ravel(); be = h(self.beta).ravel()
        if not self.ident:
            P = P[self.ia][:, self.ib]; al = al[self.ia]; be = be[self.ib]
        return dict(P=P, alpha=al, beta=be, w=[], z=np.zeros(0), lambdas=np.zeros(0))

    def device_point(self):
        import cupy as cp
        L = self.L; D = self.k.D2 * self.t2; P = cp.empty((L * L, L * L))
        for x in range(L):
            Q = self.la[x][:, None, None] + (self.lb - D[x][:, None])[None, :, :] - D[:, None, :]
            P[x * L:(x + 1) * L] = cp.exp(Q).reshape(L, L * L)
        al = self.alpha.ravel(); be = self.beta.ravel()
        if not self.ident:
            ia = cp.asarray(self.ia); ib = cp.asarray(self.ib); P = P[ia][:, ib]; al = al[ia]; be = be[ib]
        return dict(P=P, z=cp.zeros(0), alpha=al, beta=be, w=[], lambdas=cp.zeros(0))


def make(pb, gpu, cfg):
    if not enabled(): return None
    g = grid_of(pb)
    if g is None: return None
    en = GridOT(pb, gpu, g); en.configure(cfg)
    return en


def dense_cost(pb, g, xp):
    """Dense model cost C / cmax (the engine Model layout) from the grid: C = ((dx^2 + dy^2) * multiplier) / scale,
    built by broadcasting one-coordinate integer squares. Only for integer coordinates, where every term is exact in
    FP64 and C equals devgen.fill bitwise; returns None otherwise."""
    L, h, f, ia, ib = g
    X = np.asarray(pb.cost.data['x'], float)
    if not (np.all(X == np.rint(X)) and np.all(np.asarray(pb.cost.data['y'], float) == np.rint(np.asarray(pb.cost.data['y'], float)))): return None
    p = np.arange(L, dtype=float) * h; D = xp.asarray((p[:, None] - p[None, :]) ** 2)
    mult = float(pb.cost.data.get('multiplier', 1.)); scale = float(pb.cost.scale)
    m = L * L; s_max = float(2 * D.max()) if xp is np else float(2 * D.max().get())
    cmax = float((s_max * mult) / scale)          # = max C (rounding is monotone), as devgen's xp.abs(C).max()
    if xp is np:
        C = np.empty((m, m)); _fill(C, D, mult, scale, cmax)
    else:
        C = xp.empty((m, m))
        for x in range(L):
            C[x * L:(x + 1) * L] = (((D[x][None, :, None] + D[:, None, :]).reshape(L, m) * mult) / scale) / cmax
    if not (np.array_equal(ia, np.arange(m)) and np.array_equal(ib, np.arange(m))):
        C = C[xp.asarray(ia)][:, xp.asarray(ib)]
    return C, cmax


from numba import njit


@njit(cache=True)
def _fill(C, D, mult, scale, cmax):
    L = D.shape[0]
    for x in range(L):
        for y in range(L):
            r = x * L + y
            for u in range(L):
                dxu = D[x, u]; o = u * L
                for v in range(L):
                    C[r, o + v] = (((dxu + D[y, v]) * mult) / scale) / cmax
