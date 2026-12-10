"""SIMD FP64 kernels for the CPU early steps (bounded vector route, no anchor, at most one row-wise side row).

install(en) replaces, on the CPU only and only where the route matches:
  k.project       -> vroots   (row roots from C, column roots from a cached C^T; formula of qform.qroots plus the
                               row-wise term sw_i V_j that qblock adds)
  k.stats         -> vsums    (row/column sums and the row-wise side value; moments=False only)
  qform qkkt, engine_cap_cpu kktb/qsums/rwroot -> SIMD ports with the same arguments
  generic_side.rowwise_project -> vrwproj (one row at a time; same Newton/bracket/fallback rule)
  en.point        -> vpoint   (dense plan and Z for the switch)
Every acceptance rule (root tolerance, statistics, gates, certificate) is unchanged; the changes are vector
instructions, a polynomial FP64 exponential (vexp, as in engine_cap_cpu) and reassociated FP64 sums.
Enabled on Linux x86-64; other platforms use the portable NumPy path."""
import ctypes, hashlib, os, subprocess, time, types
from pathlib import Path
import numpy as np
from native_library import LINUX_X86


def _slack_p1():
    """Slack kernel in Phase I (always on in this package; see slack_rule.SLACK_P1)."""
    import slack_rule
    return slack_rule.enabled()

_LIB = None
INFO = dict(installed=[])


def enabled():
    return LINUX_X86


def lib():
    global _LIB
    if _LIB is None:
        src = Path(__file__).with_name('simd_p1.cpp'); key = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
        cache = Path('/tmp') / ('lcot34-native-' + str(os.getuid())); cache.mkdir(exist_ok=True)
        so = cache / f'simd_p1-{key}.so'
        if not so.exists():
            tmp = cache / f'simd_p1-{key}.{os.getpid()}.so'
            subprocess.run(['g++', '-O3', '-march=native', '-std=c++17', '-fopenmp-simd', '-fno-math-errno', '-fno-trapping-math', '-mprefer-vector-width=512',
                            '-fPIC', '-shared', str(src), '-o', str(tmp)], check=True)
            tmp.replace(so)
        L = ctypes.CDLL(str(so)); L.vroots.restype = ctypes.c_int; L.roots34v.restype = ctypes.c_int
        L.vrwroot.restype = ctypes.c_int; L.vrwproj.restype = ctypes.c_int
        _LIB = L
    return _LIB


def _p(a):
    return ctypes.c_void_p(0) if a is None else ctypes.c_void_p(a.ctypes.data)


def _c(a):
    return np.ascontiguousarray(a, dtype=float)


def _route_ok(en):
    k = en.k
    if k.gpu or not k.finite or getattr(k, 'generic_side34', False) or getattr(k, 'dense_u', False): return False
    if not isinstance(k.C, np.ndarray) or not k.C.flags.c_contiguous: return False
    rows = k.rows
    if len(rows) > 1: return False
    if rows and not (rows[0].kind == 'rowwise' and rows[0].data['V'].shape[1] == 1 and bool(np.all(rows[0].data['X'] == 0))): return False
    return True


def install(en, route):
    """Install the SIMD kernels on a CPU bounded vector engine; returns the list of replaced parts."""
    use_slack = False
    if _slack_p1():
        import slack_rule
        use_slack = slack_rule.enabled()
    # GPU slack: gfuse (slack_gpu/gfuse.py) installs its own slack root.
    if not enabled() or route != 'vector': return []
    if en.k.gpu:
        import gfuse; d = gfuse.install(en, route); INFO['installed'] = d; return d
    if not en.k.gpu and getattr(en.k, 'generic_side34', False):
        import simd_gside; d = simd_gside.install(en); INFO['installed'] = d; return d
    if not _route_ok(en): return []
    L = lib(); k = en.k; done = []
    C = k.C; CT = getattr(k, 'qform_CT', None)
    if CT is None: CT = np.empty((k.n, k.m)); L.vtranspose(_p(C), ctypes.c_int(k.m), ctypes.c_int(k.n), _p(CT))
    a = _c(k.a); b = _c(k.b); cap = float(k.capacity)
    ga = np.log(cap) + np.log(a); gb = np.log(cap) + np.log(b); la_, lb_ = np.log(a), np.log(b)
    orig_project, orig_stats = k.project, k.stats
    nrows = len(k.rows)

    def V():
        return _c(k.rows[0].data['V'][:, 0]) if nrows else None

    def usable(state):
        return state.anchor is None and len(state.sw) == nrows

    def project(self, state, target, axis, initial, deadline):
        if not usable(state): return orig_project(state, target, axis, initial, deadline)
        if time.monotonic() >= deadline: raise TimeoutError('SIMD root deadline')
        la = _c(state.la); lb = _c(state.lb); sw = _c(state.sw[0]) if nrows else None; g = V()
        if axis == 1: M, lout, lin, gout, gin, win, s, t = C, la, lb, ga, lb_, b, sw, g
        else: M, lout, lin, gout, gin, win, s, t = CT, lb, la, gb, la_, a, g, sw
        out = np.empty(M.shape[0]); cnt = ctypes.c_int64()
        code = L.vroots(_p(M), ctypes.c_int(M.shape[0]), ctypes.c_int(M.shape[1]), _p(lout), _p(lin), ctypes.c_double(float(state.T)),
                        _p(gout), _p(gin), _p(win), ctypes.c_double(float(win.sum())), ctypes.c_double(cap), _p(s), _p(t),
                        _p(_c(target)), _p(_c(initial)), ctypes.c_double(k.root_tol), ctypes.c_double(float(deadline)), _p(out), ctypes.byref(cnt))
        k.root_steps += cnt.value
        if code == -2: raise TimeoutError('SIMD root deadline')
        if code: raise RuntimeError('SIMD root failed at row ' + str(code - 1))
        return out
    k.project = types.MethodType(project, k); done.append('project')

    def stats(self, state, moments=False):
        if moments or not usable(state): return orig_stats(state, moments)
        r = np.empty(k.m); c = np.empty(k.n); sd = np.empty(k.m) if nrows else None
        L.vsums(ctypes.c_int(k.m), ctypes.c_int(k.n), _p(_c(state.la)), _p(_c(state.lb)), _p(_c(state.sw[0]) if nrows else None), _p(V()),
                ctypes.c_double(float(state.T)), _p(C), _p(a), _p(b), ctypes.c_double(cap), _p(r), _p(c), _p(sd))
        return r, c, ([sd] if nrows else []), np.zeros(k.n), np.zeros(())
    k.stats = types.MethodType(stats, k); done.append('stats')

    # ctypes ports with identical argument lists
    import qform
    Q = qform._lib(); L.vqkkt.argtypes = Q.qkkt.argtypes; Q.qkkt = L.vqkkt; done.append('qkkt')
    from engine_cap import _cpu_lib
    E = _cpu_lib(); E.kktb = L.vkkt; E.qsums = L.vsums; E.rwroot = L.vrwroot; done += ['kktb', 'qsums', 'rwroot']

    if nrows:
        import generic_side
        orig_rw = generic_side.rowwise_project
        def rowwise_project(side, base, w, deadline):
            kk = side.k; row = side.rows[0]
            if kk is not k or not usable(base) or row.sense not in ('eq', 'le'): return orig_rw(side, base, w, deadline)
            m, n = k.m, k.n; x = np.empty(m); rr = np.empty(m); cc = np.empty(n); sv = np.empty(m)
            its = np.empty(m, np.int32); ina = np.empty(m, np.int32); g = V()
            bad = L.vrwproj(ctypes.c_int(m), ctypes.c_int(n), _p(_c(base.la)), _p(_c(base.lb)), _p(_c(base.sw[0])), _p(g),
                            ctypes.c_double(float(base.T)), _p(C), ctypes.c_double(cap), _p(a), _p(b), _p(_c(row.rhs)),
                            ctypes.c_int(1 if row.sense == 'le' else 0), _p(_c(w[0])), _p(x), _p(rr), _p(cc), _p(sv), _p(its), _p(ina),
                            ctypes.c_double(float(deadline)))
            if bad == -2: raise TimeoutError('General bounded rowwise side deadline')
            if bad: raise RuntimeError('General bounded rowwise side root failed')
            k.primal_screen31 = max(float(np.linalg.norm(np.concatenate((rr - k.a, cc - k.b))) / (1 + np.linalg.norm(np.concatenate((k.a, k.b))))),
                                    float(np.linalg.norm(sv) / (1 + np.linalg.norm(row.rhs))))
            side.last_root_stats = [dict(iterations=int(its.max()), rows=m, inactive=int(ina.sum()), simd=True)]
            return [x]
        if use_slack and k.rows[0].sense == 'le':
            L.vrwproj_slack.restype = ctypes.c_int
            row_slack = None

            def slack_rowwise_project(side, base, w, deadline):
                nonlocal row_slack
                if side.k is not k or not usable(base) or side.rows[0].sense != 'le':
                    return rowwise_project(side, base, w, deadline)

                if time.monotonic() >= deadline:
                    raise TimeoutError('General bounded rowwise side deadline')
                m, n = k.m, k.n
                la, lb, sw = _c(base.la), _c(base.lb), _c(base.sw[0])
                T = ctypes.c_double(float(base.T))
                g, rhs, x0 = V(), _c(side.rows[0].rhs), _c(w[0])
                x, rr, cc, sv = np.empty(m), np.empty(m), np.empty(n), np.empty(m)
                if row_slack is None:
                    # In q = ... - T*C - x*g, k.C is the coefficient of T,
                    # and g is the actual exponent coefficient of x (centred by Phase I).
                    # Use entrywise max-absolute norms in these units, with no factor of T.
                    cost_norm = max(float(C.max()), -float(C.min()))
                    row_norm = max(float(g.max()), -float(g.min()))
                    # The scale rule needs positive, finite norms for this route.
                    if not (0. < cost_norm < np.inf and 0. < row_norm < np.inf):
                        raise ValueError('SIMD row slack requires positive finite cost and row norms')
                    gamma = cost_norm / row_norm
                    if not 0. < gamma < np.inf:
                        raise ValueError('SIMD row slack requires positive finite gamma')
                    bound = slack_rule.scale_v(np, rhs, a * g.min())
                    L.vsums(ctypes.c_int(m), ctypes.c_int(n), _p(la), _p(lb), _p(sw), _p(g),
                            T, _p(C), _p(a), _p(b), ctypes.c_double(cap), _p(rr), _p(cc), _p(sv))
                    row_slack = slack_rule.RowSlack(np, rhs, sv, bound, gamma)
                    slack_rule.register('simd_p1', row_slack)

                abs_f = np.empty(m)
                its = np.empty(m, np.int32)
                bad = L.vrwproj_slack(ctypes.c_int(m), ctypes.c_int(n), _p(la), _p(lb), _p(sw), _p(g),
                                     T, _p(C), ctypes.c_double(cap), _p(a), _p(b), _p(rhs), _p(x0),
                                     _p(row_slack.log_s), _p(row_slack.gamma), _p(x), _p(rr), _p(cc),
                                     _p(sv), _p(abs_f), _p(its), ctypes.c_double(float(deadline)))
                if bad == -2:
                    raise TimeoutError('General bounded rowwise side deadline')
                if bad:
                    raise RuntimeError(f'General bounded rowwise slack root failed at row {bad - 1}')
                k.primal_screen31 = max(
                    float(np.linalg.norm(np.concatenate((rr - k.a, cc - k.b))) /
                          (1 + np.linalg.norm(np.concatenate((k.a, k.b))))),
                    float(np.linalg.norm(sv) / (1 + np.linalg.norm(rhs))))
                iterations = int(its.max())
                side.last_root_stats = [dict(iterations=iterations, rows=m, inactive=0, simd=True)]
                row_slack.commit(x, abs_f, iterations)
                return [x]

            generic_side.rowwise_project = slack_rowwise_project
        else:
            generic_side.rowwise_project = rowwise_project
        done.append('rowwise_project')

    orig_point = en.point
    def point(self=None):
        q = en.q
        if not usable(q): return orig_point()
        sc = en.objective_scale
        aa = _c(k.host(en.a) * sc); bb = _c(k.host(en.b) * sc); w = [_c(k.host(v) * sc) for v in en.w]
        P = np.empty(k.pb.shape); Z = np.empty(k.pb.shape)
        # original-coordinate row data (inside centring.original the engine row holds V_original)
        g = V() if nrows else None
        if nrows:
            pr = k.pb.rows[0]; assert pr.kind == 'rowwise' and np.allclose(pr.data['V'][:, 0], g, rtol=0, atol=0)
        L.vpoint(ctypes.c_int(k.m), ctypes.c_int(k.n), _p(_c(q.la)), _p(_c(q.lb)), _p(_c(q.sw[0]) if nrows else None), _p(g),
                 ctypes.c_double(float(q.T)), _p(C), _p(a), _p(b), ctypes.c_double(cap), ctypes.c_double(float(sc)), _p(aa), _p(bb),
                 _p(w[0] if nrows else None), _p(P), _p(Z))
        return dict(P=P, alpha=aa, beta=bb, w=w, z=Z, lambdas=np.zeros(len(w)))
    en.point = point; done.append('point')
    INFO['installed'] = done
    return done
