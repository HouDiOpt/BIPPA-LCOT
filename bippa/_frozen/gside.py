"""Fused CPU kernels for a bounded model with centred scalar side rows.

Projected damped Newton on the side dual (generic_side.solve), with fused evaluation:
  - qblock(state) = la 1^T + 1 lb^T + G, with G = -T C + sum_k sw_k D'_k cached per (T, sw) (one fused pass per step
    for all centred side rows);
  - the side-dual evaluation is one fused C++ pass (gside_cpu.geval) over all entries.
The arithmetic differs from numpy only in association order (iterates equal to rounding). The L1 row is expanded
once into a dense array (m n doubles).
"""
import ctypes, hashlib, os, subprocess, time
from pathlib import Path
import numpy as np
from native_library import LINUX_X86


def _slack_p1():
    """Slack kernel in Phase I (always on in this package; see slack_rule.SLACK_P1)."""
    import slack_rule
    return slack_rule.enabled()

_L = None
TIMES = dict(gfill=0., qrows=0., geval=0., calls=0)


def _lib():
    global _L
    if _L is None:
        src = Path(__file__).with_name('gside_cpu.cpp'); vec = Path(__file__).with_name('gside_vec.cpp')
        key = hashlib.sha256(src.read_bytes() + vec.read_bytes()).hexdigest()[:16]
        cache = Path('/tmp') / ('lcot-caps7-' + str(os.getuid())); cache.mkdir(exist_ok=True); so = cache / f'gside-{key}.so'
        if not so.exists():
            tmp = cache / f'gside-{key}.{os.getpid()}'
            subprocess.run(['g++', '-O3', '-march=native', '-std=c++17', '-ffast-math', '-fopenmp-simd', '-fPIC', '-c', str(vec), '-o', str(tmp) + '.v.o'], check=True)
            subprocess.run(['g++', '-O3', '-march=native', '-std=c++17', '-fno-math-errno', '-fno-trapping-math', '-fPIC', '-c', str(src), '-o', str(tmp) + '.c.o'], check=True)
            subprocess.run(['g++', '-shared', str(tmp) + '.c.o', str(tmp) + '.v.o', '-o', str(tmp) + '.so', '-lmvec', '-lm'], check=True)
            Path(str(tmp) + '.so').replace(so)
        _L = ctypes.CDLL(str(so))
    return _L


def applies(en):
    k = getattr(en, 'k', None)
    return LINUX_X86 and k is not None and not k.gpu and getattr(k, 'finite', False) and getattr(k, 'generic_side34', False) and \
        getattr(k, 'centring', {}).get('kind') == 'scalar' and len(k.rows) <= 16


def install(en):
    use_slack = False
    if _slack_p1():
        import slack_rule

        use_slack = slack_rule.enabled()
        if use_slack:
            k = getattr(en, 'k', None)
            # GPU slack: the generic GPU route (slack_gpu/gsideg.py) installs its own slack root.
    if not applies(en): return False
    k = en.k; L = _lib(); m, n = k.m, k.n; R = len(k.rows)
    vp = lambda a: ctypes.c_void_p(a.ctypes.data)
    raw = []
    for j in range(R):
        M = k.operator_cache34[j]
        if M is None:
            M = np.empty((m, n))
            for s in range(0, m, 256): M[s:s + 256] = k.centring['original'](j, slice(s, min(m, s + 256)), slice(None))
        raw.append(np.ascontiguousarray(M, dtype=np.float64))
    k.gside_raw = raw
    rp = np.ascontiguousarray(np.stack([sh[0] for sh in k.centring['shifts']])); cc = np.ascontiguousarray(np.stack([sh[1] for sh in k.centring['shifts']]))
    # centred rows once (same elementwise arithmetic as centring.centred: D - (r - mu) - c), served as views
    cen_rows = [np.ascontiguousarray(raw[j] - rp[j][:, None] - cc[j][None, :]) for j in range(R)]; k.gside_centred = cen_rows
    spec0 = k.centring
    spec0['original'] = lambda j, rs, cs: raw[j][rs, cs]
    spec0['centred'] = lambda j, rs, cs: cen_rows[j][rs, cs]
    k.side_block = spec0['centred']
    Dp = np.array([M.ctypes.data for M in cen_rows], dtype=np.int64); Dp_raw = np.array([M.ctypes.data for M in raw], dtype=np.int64)
    C = np.ascontiguousarray(k.C, dtype=np.float64); a = np.ascontiguousarray(k.a); b = np.ascontiguousarray(k.b)
    ca = float(k.capacity) * a; lua = np.log(ca); lub = np.log(b)    # U = ca_i b_j, log U = lua_i + lub_j
    cache = {}; zr, zc = np.zeros_like(rp), np.zeros_like(cc); spec = k.centring

    def G(state):
        # rows in the coordinates the kernel currently presents: centred (engine) or original (centring.original)
        cen = k.side_block is spec['centred']
        sw = tuple(float(np.asarray(v).ravel()[0]) for v in state.sw); key = (float(state.T), sw, cen)
        if key not in cache:
            t = time.monotonic()
            if len(cache) >= 2: cache.pop(next(iter(cache)))
            g = np.empty((m, n)); swa = np.array(sw)          # keep every array passed by pointer alive during the call
            L.gfill(ctypes.c_int(m), ctypes.c_int(n), ctypes.c_int(R), ctypes.c_double(float(state.T)), vp(C),
                    vp(swa), vp(Dp if cen else Dp_raw), vp(zr), vp(zc), vp(g))
            cache[key] = g; TIMES['gfill'] += time.monotonic() - t
        return cache[key]
    k.gside_G = G                                          # base G for the SIMD kernels
    orig_q = k.qblock

    def qblock(state, rs, cs):
        if state.anchor is not None or len(state.sw) != R: return orig_q(state, rs, cs)
        g = G(state)
        if cs == slice(None) and rs.step in (None, 1):
            t = time.monotonic(); s, e = rs.start or 0, min(rs.stop, m); out = np.empty((e - s, n))
            la_ = np.ascontiguousarray(state.la, dtype=np.float64); lb_ = np.ascontiguousarray(state.lb, dtype=np.float64)
            L.qrows(ctypes.c_int(s), ctypes.c_int(e), ctypes.c_int(n), vp(la_), vp(lb_), vp(g), vp(out)); TIMES['qrows'] += time.monotonic() - t
            return out
        return state.la[rs, None] + state.lb[None, cs] + g[rs, cs]
    k.qblock = qblock
    side = en.side; le = np.array([r.sense == 'le' for r in k.rows]); rhs = np.concatenate([np.asarray(r.rhs, dtype=float) for r in k.rows])
    use_slack = use_slack and bool(le.any())
    slack_state = None

    def solve_slack(evaluate, v):
        nonlocal slack_state
        indices = np.flatnonzero(le)
        diagonal = (indices, indices)
        log_s = getattr(en, '_gside_log_s', None)
        if log_s is None:
            # gfill uses -T * C and geval uses -x[j] * cen_rows[j].
            # Their entrywise max-absolute norms are in the plan exponent's units.
            cost_norm = max(abs(float(C.min())), abs(float(C.max())))
            rows = [cen_rows[j] for j in indices]
            row_mins = [row.min(axis=1) for row in rows]
            row_norms = np.array([max(abs(float(lo.min())), abs(float(row.max())))
                                  for lo, row in zip(row_mins, rows)])
            if not np.isfinite(cost_norm) or cost_norm <= 0 or not np.all(np.isfinite(row_norms) & (row_norms > 0)):
                # The shared ratio does not define a positive finite gamma for a zero cost or row.
                raise ValueError('gside slack requires finite nonzero cost and inequality row norms')
            c = rhs[indices]
            V = slack_rule.scale_v(np, c, np.array([a @ lo for lo in row_mins]))
            base_f, _, _, _, _ = evaluate(np.zeros(R), hessian=False)
            initial = slack_rule.RowSlack(np, c, base_f[indices] + c, V, cost_norm / row_norms)
            if slack_state is None:
                slack_state = initial
                slack_rule.register('gside', slack_state)
            else:
                # start_rule can restore the engine snapshot after its trial step.
                # Reinitialize at the restarted base and retain the root statistics.
                slack_state.log_s = initial.log_s
        else:
            slack_state.log_s = log_s

        def evaluate_slack(x):
            f, H, value, rr, cc_ = evaluate(x)
            with np.errstate(over='ignore'):
                s = slack_state.value(x[indices])
                f[indices] += s
                H[diagonal] += s / slack_state.gamma
                value += float(slack_state.gamma @ s)
            return f, H, value, rr, cc_

        f, H, value, rr, cc_ = evaluate_slack(v)
        backtracks = 0
        for iteration in range(160):
            abs_f = float(np.max(np.abs(f)))
            if abs_f <= 1e-11:
                break
            reg = 1e-14 * max(float(np.max(np.abs(np.diag(H)), initial=0)), 1e-300)
            try:
                direction = np.linalg.solve(H + np.eye(len(H)) * reg, f)
            except np.linalg.LinAlgError:
                direction = np.linalg.lstsq(H, f, rcond=1e-14)[0]
            radius = 1. + float(np.max(np.abs(v), initial=0.))
            if not np.isfinite(direction).all() or float(f @ direction) <= 0:
                direction = f.copy()
                magnitude = float(np.max(np.abs(direction), initial=0.))
                if magnitude > 0:
                    direction *= radius / magnitude
            magnitude = float(np.max(np.abs(direction), initial=0.))
            if magnitude > radius:
                direction *= radius / magnitude
            step = 1.
            for line in range(40):
                trial = v + step * direction
                new_f, new_H, new_value, new_rr, new_cc = evaluate_slack(trial)
                slope = float((-f) @ (trial - v))
                if slope <= 0 and float(new_value) <= float(value) + 1e-4 * slope + 2e-15 * max(1., abs(float(value))):
                    v, f, H, value, rr, cc_ = trial, new_f, new_H, new_value, new_rr, new_cc
                    break
                step *= .5
                backtracks += 1
            else:
                raise RuntimeError('General side Newton line search failed')
        else:
            raise RuntimeError('General side Newton did not converge')
        marginal = np.linalg.norm(np.concatenate((rr - k.a, cc_ - k.b))) / (1 + np.linalg.norm(np.concatenate((k.a, k.b))))
        k.primal_screen31 = max(float(marginal), float(np.linalg.norm(f) / (1 + np.linalg.norm(rhs))))
        side.last_root_stats = [dict(iterations=iteration + 1, backtracks=backtracks, residual=abs_f,
                                     method='coupled scalar slack Newton (fused CPU)')]
        slack_state.commit(v[indices], abs_f, iteration + 1)
        # commit replaces log_s, so a shallow engine snapshot can restore this array.
        en._gside_log_s = slack_state.log_s
        return [v[j:j + 1] for j in range(R)]

    def solve(base, w, deadline):
        """generic_side.solve with the fused evaluation (same Newton, line search and stopping rule)."""
        assert k.side_block is spec['centred']
        count = R; v = np.concatenate([np.asarray(x, dtype=float) for x in w])
        if not use_slack:
            v = np.where(le, np.maximum(v, 0), v)
        g = G(base); la = np.ascontiguousarray(base.la, dtype=np.float64); lb = np.ascontiguousarray(base.lb, dtype=np.float64)
        def evaluate(x, hessian=True):
            if time.monotonic() >= deadline: raise TimeoutError('General side Newton deadline')
            t = time.monotonic(); f = np.zeros(R); H = np.zeros((R, R)); val = ctypes.c_double(0.); rr = np.empty(m); cc_ = np.empty(n)
            x = np.ascontiguousarray(x, dtype=np.float64)
            L.geval(ctypes.c_int(m), ctypes.c_int(n), ctypes.c_int(R), vp(la), vp(lb), vp(g), vp(Dp), vp(zr), vp(zc),
                    vp(x), vp(lua), vp(lub), vp(ca), vp(b), ctypes.c_int(1 if hessian else 0),
                    vp(f), vp(H), ctypes.byref(val), vp(rr), vp(cc_))
            TIMES['geval'] += time.monotonic() - t; TIMES['calls'] += 1
            return f - rhs, H, float(rhs @ x) + val.value, rr, cc_
        if use_slack:
            return solve_slack(evaluate, v)
        f, H, value, rr, cc_ = evaluate(v); backtracks = 0
        for iteration in range(160):
            projected = np.where(le, v - np.maximum(v + f, 0), -f)
            if float(np.max(np.abs(projected))) <= 1e-11: break
            vv, ff, hh = v, f, H
            active = (~le) | (vv > 0) | (ff > 0)
            direction = np.zeros(count); block = hh[np.ix_(active, active)]
            reg = 1e-14 * max(float(np.max(np.abs(np.diag(block)), initial=0)), 1e-300)
            try: direction[active] = np.linalg.solve(block + np.eye(len(block)) * reg, ff[active])
            except np.linalg.LinAlgError: direction[active] = np.linalg.lstsq(block, ff[active], rcond=1e-14)[0]
            radius = 1. + float(np.max(np.abs(vv), initial=0.))
            if not np.isfinite(direction).all() or float(ff @ direction) <= 0:
                direction = np.where(active, ff, 0.)
                magnitude = float(np.max(np.abs(direction), initial=0.))
                if magnitude > 0: direction *= radius / magnitude
            magnitude = float(np.max(np.abs(direction), initial=0.))
            if magnitude > radius: direction *= radius / magnitude
            step = 1.
            for line in range(40):
                trial = v + step * direction; trial = np.where(le, np.maximum(trial, 0), trial)
                new_f, new_H, new_value, new_rr, new_cc = evaluate(trial)
                slope = float((-f) @ (trial - v))
                if slope <= 0 and float(new_value) <= float(value) + 1e-4 * slope + 2e-15 * max(1., abs(float(value))):
                    v, f, H, value, rr, cc_ = trial, new_f, new_H, new_value, new_rr, new_cc; break
                step *= .5; backtracks += 1
            else: raise RuntimeError('General side Newton line search failed')
        else: raise RuntimeError('General side Newton did not converge')
        violations = np.where(le, np.maximum(f, 0), f)
        marginal = np.linalg.norm(np.concatenate((rr - k.a, cc_ - k.b))) / (1 + np.linalg.norm(np.concatenate((k.a, k.b))))
        k.primal_screen31 = max(float(marginal), float(np.linalg.norm(violations) / (1 + np.linalg.norm(rhs))))
        side.last_root_stats = [dict(iterations=iteration + 1, backtracks=backtracks, projected_residual=float(np.max(np.abs(projected))),
                                     method='coupled scalar projected Newton (fused CPU)')]
        return [v[j:j + 1] for j in range(count)]
    side._gside_original = side.solve; side.solve = solve
    return True
