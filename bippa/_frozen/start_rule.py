"""Shared Phase I initialization and residual balancing.

1. Trial first step. From the product plan, the first Phase-I step is taken at rho = RHO_TRY. If it already reaches
   eta_max <= ACCEPT, the run continues from it; otherwise the trial is discarded (engine state restored to the product
   plan) and the run starts at the package's default rho0. The rejected trial is charged.
2. Balance measure. The Phase-I rho balance compares eta_p with max(eta_d, eta_kappa), where
   eta_kappa = kappa / (1 + |p| + |d|) and kappa = (p - d) - y^T r + sum_le |w| (rhs - A(P))^+
   = sum P S^+ + sum (U - P) S^- + le slack terms: the duality gap without the cross term y^T r of the primal
   residual r. r comes from one plan-sum pass at each check (charged).
"""

# Drivers share this implementation of the Phase I trial step and residual balancing.
import numpy as np

RHO_TRY = 0.01
ACCEPT = 1e-2
BALANCE = 'kappa'
INFO = []


def _host(x):
    return x.get() if hasattr(x, 'get') else np.asarray(x)


def _capture_patches(en):
    """Make the charged statistics keep their plan sums (row sums, column sums, side values) so that eta_kappa needs
    no extra pass: exact source copies of generic_stats.observe and side_fast.FastScalar.stats with one capture line."""
    import inspect, textwrap, sys
    def patch(func, owner, name, marker, line):
        src = textwrap.dedent(inspect.getsource(func)); assert src.count(marker) == 1, (name, marker)
        ind = src.split(marker)[0].split('\n')[-1]
        src = src.replace(marker, line + '\n' + ind + marker)
        ns = dict(vars(sys.modules[func.__module__])); exec(compile(src, '<start_rule:%s>' % name, 'exec'), ns)
        setattr(owner, name, ns[func.__name__])
    fast = getattr(en, 'fast_side', None)
    if fast is not None and type(fast).__name__ == 'FastScalar' and not getattr(type(fast), '_kres_patched', False):
        cls = type(fast)
        patch(cls.stats, cls, 'stats', 'rm = xp.concatenate((rs[:, 0] - k.a, col - k.b))', 'self._kres = (rs[:, 0], col, side)')
        cls._kres_patched = True
    if getattr(en.k, 'generic_side34', False):
        import generic_stats
        if not getattr(generic_stats, '_kres_patched', False):
            patch(generic_stats.observe, generic_stats, 'observe', 'rm=xp.concatenate((row-k.a,col-k.b))', 'en._kres=(row,col,side)')
            generic_stats._kres_patched = True


def kappa_eta(en, route, ev):
    """eta_kappa from the check's (pobj, dobj) and the plan sums its statistics pass already computed (no extra pass)."""
    p, d = float(ev['pobj']), float(ev['dobj'])
    if route == 'separable':
        r, c, obj, side, _ = en.stats(); sc = en.scale
        yr = float(_host(((r - en.a) * (en.alpha * sc)).sum()) + _host(((c - en.b) * (en.beta * sc)).sum())) + float(en.w * sc) * float(side - en.rhs)
        slack = abs(float(en.w * sc)) * max(float(en.rhs - side), 0.)
        return max(p - d - yr + slack, 0.) / (1 + abs(p) + abs(d))
    k = en.k; fast = getattr(en, 'fast_side', None); kind = type(fast).__name__ if fast is not None else None
    if kind == 'Fast': row, col, side = fast.rs[:, 0], fast.col, [fast.rs[:, 4]]
    elif kind in ('FastScalar', 'FastScalarN'): row, col, side = fast._kres; side = [side[j:j + 1] for j in range(len(k.rows))]
    elif getattr(k, 'generic_side34', False): row, col, side = en._kres
    else:
        st, col, _ = en._kkt23; row = st[:, 0]
        side = [st[:, 10] if r.kind == 'rowwise' else st[:, 10].sum(keepdims=True) for r in k.rows]
    from contextlib import nullcontext
    if fast is not None: ctx = nullcontext()
    else:
        from centring import original; ctx = original(en)
    with ctx:
        sc = en.objective_scale
        yr = float(_host((row - k.a) @ (en.a * sc))) + float(_host((col - k.b) @ (en.b * sc))); slack = 0.
        for rr, val, w in zip(k.rows, side, en.w):
            res = _host(val) - _host(rr.rhs); ww = _host(w) * sc
            yr += float(np.sum(ww * res))
            if rr.sense == 'le': slack += float(np.sum(np.abs(ww) * np.maximum(-res, 0.)))
    return max(p - d - yr + slack, 0.) / (1 + abs(p) + abs(d))


def install_balance(en, route):
    bal = BALANCE
    _capture_patches(en)
    import sys
    import unified_rule
    orig = unified_rule.residual_pair
    if getattr(orig, '_rho_try', False): orig = orig._orig
    def pair(ev, cfg):
        if cfg['balance_dual'] == 'kappa':
            return ev['eta_p'], max(ev['eta_d'], ev.get('eta_kappa', ev['eta_g']))
        if cfg['balance_dual'] == 'max':
            return ev['eta_p'], max(ev['eta_d'], ev['eta_g'], ev['complementarity_l2'] / (1 + abs(ev['pobj']) + abs(ev['dobj'])))
        return orig(ev, cfg)
    pair._rho_try = True; pair._orig = orig
    for mod in list(sys.modules.values()):
        if getattr(mod, 'residual_pair', None) is orig: setattr(mod, 'residual_pair', pair)
    en.cfg['balance_dual'] = bal
    return bal


def install(en, route):
    bal = install_balance(en, route)
    rho_try = RHO_TRY; accept = ACCEPT
    sep = route == 'separable'
    getr = (lambda: en.eps) if sep else (lambda: en.rho)
    def setr(v):
        if sep: en.eps = v
        else: en.rho = en.eps = v
    snap = {k: (list(v) if isinstance(v, list) else v) for k, v in en.__dict__.items()}
    rec = dict(rho_try=rho_try, accept=accept, rho_default=float(getr()), state='pending', balance=bal or 'pkg', kappa=[]); INFO.append(rec)
    step0, adapt0 = en.step, en.adapt
    setr(rho_try)

    def step(deadline, *a, **k):
        return step0(deadline, *a, **k)

    def adapt(ev):
        if bal == 'kappa':
            ev = dict(ev, eta_kappa=kappa_eta(en, route, ev)); rec['kappa'].append((float(ev['eta_g']), ev['eta_kappa']))
        if rec['state'] == 'pending':
            rec['eta_trial'] = float(ev['eta_max'])
            if ev['eta_max'] <= accept:
                rec['state'] = 'accepted'
            else:
                rec['state'] = 'rejected'
                cur_step, cur_adapt = en.step, en.adapt
                en.__dict__.clear(); en.__dict__.update({k: (list(v) if isinstance(v, list) else v) for k, v in snap.items()})
                en.step, en.adapt = cur_step, cur_adapt
                setr(rec['rho_default'])
                return
        return adapt0(ev)
    en.step = step; en.adapt = adapt
    return rec
