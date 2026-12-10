"""Coarse-to-fine initialization for grid transport with a cost constraint.

Usage: c2f.py PACKAGE INPUT_DIR DEVICE OUT [--tol 1e-8] [--cap 900] [--off] [knob=value ...]
Default options: --start dual --rho0 1e-4 --wit coarse --coarse_tol 1e-6 --lift 1e-8 --shift 0 --min_l 128.

Gate (grid metadata present): manifest geometry 'G2' with L, l1 cost on i/L coordinates covering the full
L x L grid (runtime.canonical), L even, one scalar 'cost' row. Any other input runs the standard solver.

Coarse problem: 2 x 2 blocks of the grid. A_I = sum of a_i over the children of I (B_J likewise); the cost
and the side row keep the same kinds on the coarse grid I / (L/2). The right-hand side shifts by
--shift / L^2, which is zero by default. The coarse solve uses the separable Phase I when applicable.
A coarse plan Pc lifts to P_ij = Pc_IJ (a_i / A_I)(b_j / B_J), which meets the fine marginals exactly; its
side value <D, P> is recorded (lifted_side). The lifted support (16 fine entries per coarse entry) therefore
makes F marginal-feasible. These keys join F at the switch, next to the screen, the feasibility seeds
and the entropic witness (hook on engine.witness_keys). The coarse problem is solved by the same pipeline
(full and reduced phases), recursively for --levels > 1. The coarse time is charged to the total.
"""
import argparse, ast, copy, json, sys, time
from pathlib import Path
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('package'); ap.add_argument('input'); ap.add_argument('device'); ap.add_argument('out')
ap.add_argument('--switch', type=float, default=1e-3); ap.add_argument('--tol', type=float, default=1e-8)
ap.add_argument('--cap', type=float, default=900.); ap.add_argument('--coarse_tol', type=float, default=1e-6)
ap.add_argument('--lift', type=float, default=1e-8); ap.add_argument('--levels', type=int, default=1)
ap.add_argument('--off', action='store_true'); ap.add_argument('--start', default='dual', choices=('keys', 'dual'))
ap.add_argument('--rho0', type=float, default=1e-4); ap.add_argument('--wit', default='coarse', choices=('fine', 'coarse')); ap.add_argument('--shift', type=float, default=0.); ap.add_argument('--min_l', type=int, default=128); ap.add_argument('knobs', nargs='*')
args = ap.parse_args()
sys.path.insert(0, args.package)
import bootstrap
from bootstrap import load, atomic
import solver
from phase1 import make, prepare
from unified_rule import residual_pair
from balance_stats import balance as balance_statistics
from centring import original
from runtime import canonical
from lcot_bench.model import Cost, Rows
import importlib

engine = importlib.import_module('engine_unbounded')
for kv in args.knobs:
    k, v = kv.split('='); setattr(engine, k, type(getattr(engine, k))(ast.literal_eval(v)))

out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
pb = load(Path(args.input)); gpu = args.device == 'gpu'
if gpu:
    import cupy as cp
    cp.get_default_memory_pool().set_limit(size=21_000_000_000); cp.zeros(1).sum(); xp = cp
else: xp = np
sync = (lambda: cp.cuda.Device().synchronize()) if gpu else (lambda: None)
h = (lambda v: cp.asnumpy(v)) if gpu else (lambda v: np.asarray(v))
prepare(args.device)
import simd_p1; simd_p1.lib() if simd_p1.enabled() else None   # load/compile the SIMD kernels before the clock
import side_fast; side_fast._libn()                              # R > 4 side-row kernels (sidefn.cpp), before the clock
WITNESS = engine.witness_keys
CAPTURED = []     # witness keys of the last pipeline without extra keys (the coarse level)
MIN_L = args.min_l  # coarse-to-fine only from L = MIN_L on
RHS_SHIFT = args.shift   # coarse rhs = rhs - RHS_SHIFT / L^2: mean squared offset of two children from their cell centres


def grid_gate(pb):
    """(L, ia, ib) when the grid metadata is present and complete, else None."""
    man = pb.manifest or {}
    if man.get('geometry') != 'G2' or 'L' not in man: return None
    if pb.cap_product or pb.cost.kind != 'l1' or len(pb.rows) != 1 or pb.rows[0].kind != 'cost': return None
    L = int(man['L'])
    if L % 2 or L < MIN_L or L * L != len(pb.a) or L * L != len(pb.b): return None
    try: _, _, ia, ib = canonical(pb, L)
    except (AssertionError, ValueError, KeyError): return None
    return L, ia, ib


def coarsen(pb, L, ia, ib):
    """2 x 2 coarse grid problem (grid metadata kept, so Phase I takes the separable route);
    returns (coarse instance, children of each coarse source/target)."""
    lc = L // 2; nc = lc * lc
    ga = (ia // L // 2) * lc + (ia % L) // 2; gb = (ib // L // 2) * lc + (ib % L) // 2
    ma = np.argsort(ga, kind='stable').reshape(nc, 4); mb = np.argsort(gb, kind='stable').reshape(nc, 4)
    k = np.arange(nc); X = np.stack((k // lc, k % lc), 1) / lc
    r0 = pb.rows[0]; rc = dict(r0.data['cost']); assert rc['kind'] == 'sqeuclidean'
    rc['data'] = dict(rc['data'], x=X, y=X)
    pc = copy.copy(pb); pc.a = pb.a[ma].sum(1); pc.b = pb.b[mb].sum(1)
    pc.manifest = dict(geometry='G2', L=lc, coarse_of=L)
    pc.cost = Cost(pb.cost.kind, dict(pb.cost.data, x=X, y=X), pb.cost.scale)
    pc.rows = [Rows('cost', dict(cost=rc), np.asarray(r0.rhs, dtype=float) - RHS_SHIFT / L ** 2, r0.sense, r0.epsilon, r0.name)]
    return pc.validate(), ma, mb


def lifted_side(pb, keys, vals):
    """<D, P> of the lifted plan (keys, values) in the original row units."""
    rc = Cost(**pb.rows[0].data['cost']); n = len(pb.b)
    x, y = np.asarray(rc.data['x']), np.asarray(rc.data['y']); i, j = keys // n, keys % n
    D = ((x[i] - y[j]) ** 2).sum(1) * float(rc.data.get('multiplier', 1.)) / rc.scale
    return float(D @ vals)


def pipeline(pb, tol, deadline, extra=None):
    """Solve grid transport with optional additional device keys in the initial free set."""
    def capture(d, *a, **kw):
        out = WITNESS(d, *a, **kw); CAPTURED[:] = out; return out
    engine.witness_keys = (lambda d, *a, **kw: WITNESS(d, *a, **kw) + [extra]) if extra is not None else capture
    en, cfg, route = make(pb, args.device)
    import start_rule; start_rule.install(en, route)      # shared Phase-I start and balance rule
    fast = getattr(en, 'fast_side', None)
    def stats():
        if fast is not None: return fast.stats()
        with original(en): return balance_statistics(en, route, None)
    t0 = time.monotonic(); ev = stats(); en.last_pair = residual_pair(ev, cfg); best = []; reason = None
    while time.monotonic() < deadline:
        en.step(deadline); ev = stats(); sync()
        best.append(min(ev['eta_max'], best[-1]) if best else ev['eta_max'])
        if ev['eta_max'] <= args.switch: reason = 'switch'; break
        if len(best) > 50 and best[-1] > .5 * best[-51]: reason = 'no progress'; break
        en.adapt(ev)
    t1 = time.monotonic()
    with original(en):
        if gpu:
            from audit import device_point
            point = device_point(pb, en, route)
        else:
            point = en.point(pb) if route == 'separable' else en.point()
    rho0 = en.eps if route == 'separable' else en.rho
    reuse = None
    if fast is not None and pb.cost.kind != 'outer':
        reuse = (fast.C, float(en.objective_scale), getattr(fast, 'D', None) if getattr(fast, 'kind', '') == 'scalar' else None)
    if fast is not None:
        for key in ('CT', 'E', 'ET', 'rs', 'col'):
            if hasattr(fast, key): setattr(fast, key, None)
        if reuse is None:
            fast.C = None; fast.D = None; fast.k.C = None; fast.k.operator_cache34 = None
    phase1 = dict(route=route, iterations=en.it, seconds=t1 - t0, eta=float(ev['eta_max']), reason=reason, rho=float(rho0))
    del en, fast
    if gpu: cp.get_default_memory_pool().free_all_blocks()
    model = engine.Model(pb, xp, reuse)
    fs = engine.FreeSet(model, point, rho0, gpu); del point
    log = []
    ok, info = engine.run(fs, tol, deadline, log); sync()
    engine.witness_keys = WITNESS
    return ok, info, fs, phase1, log


def dual_start(pb, pc, fsc, ma, mb, keys, vals, tol, deadline, wit=None):
    """Fine stage from the lifted coarse point (no fine Phase I): beta_j = Bc_J(j), w = wc, then two c-transforms
    (alpha, then beta) on the fine reduced cost; P = the lifted coarse plan; rho0 = --rho0."""
    engine.witness_keys = (lambda d, *a, **kw: WITNESS(d, *a, **kw) + [keys]) if wit is None else (lambda d, *a, **kw: [wit, keys])
    model = engine.Model(pb, xp); d = model; cm = d.cmax; m, n = d.m, d.n
    cpt = fsc.point(); W = np.array([float(h(xp.asarray(cpt['w'][u['owner']])).ravel()[0]) for u in d.scal]) / cm
    gb = np.empty(n, dtype=np.int64); gb[mb.ravel()] = np.repeat(np.arange(len(mb)), 4)
    B = xp.asarray(cpt['beta'])[xp.asarray(gb)] / cm; A = xp.zeros(m); XR = xp.zeros(m); Z = xp.zeros(m)
    for s in range(0, m, 512):
        e = min(m, s + 512); A[s:e] = -d.S(s, e, Z, B, XR, W).min(1)
    colmin = xp.full(n, xp.inf)
    for s in range(0, m, 512):
        e = min(m, s + 512); colmin = xp.minimum(colmin, d.S(s, e, A, Z[:n] * 0, XR, W).min(0))
    B = -colmin
    P = xp.zeros((m, n)); P.ravel()[keys] = vals
    point = dict(P=P, alpha=A * cm, beta=B * cm, w=[xp.asarray([W[k] * cm]) for k in range(d.R)])
    fs = engine.FreeSet(model, point, args.rho0, gpu); del point, P
    log = []
    ok, info = engine.run(fs, tol, deadline, log); sync()
    engine.witness_keys = WITNESS
    return ok, info, fs, dict(route='coarse dual start', seconds=0., rho=args.rho0), log


def solve(pb, tol, deadline, level, rec):
    """Coarse-to-fine solve; rec collects per-level records (outermost last)."""
    g = None if args.off or level <= 0 else grid_gate(pb)
    extra = None
    if g is not None:
        L, ia, ib = g; t = time.monotonic()
        pc, ma, mb = coarsen(pb, L, ia, ib); sync(); t_build = time.monotonic() - t
        okc, infoc, fsc, p1c, _ = solve(pc, args.coarse_tol, deadline, level - 1, rec)
        Pc = fsc.point()['P']; nc = Pc.shape[0]
        I, J = xp.nonzero(Pc > args.lift * xp.asarray(pc.a)[:, None]); v = Pc[I, J]; del Pc
        if gpu: cp.get_default_memory_pool().free_all_blocks()
        mad = xp.asarray(ma); mbd = xp.asarray(mb); n = len(pb.b)
        extra = (mad[I][:, :, None].astype(xp.int64) * n + mbd[J][:, None, :]).ravel()
        Ah = xp.asarray(pc.a); Bh = xp.asarray(pc.b); fa = xp.asarray(pb.a); fb = xp.asarray(pb.b)
        lv = (v[:, None, None] * (fa[mad[I]] / Ah[I][:, None])[:, :, None] * (fb[mbd[J]] / Bh[J][:, None])[:, None, :]).ravel()
        side = lifted_side(pb, h(extra), h(lv))
        rec.append(dict(L=L, coarse_n=nc, build_seconds=t_build, coarse_seconds=time.monotonic() - t, coarse_certified=bool(okc),
                        coarse_phase1=p1c, coarse_steps=infoc.get('steps'), coarse_support=int(I.size), lifted_keys=int(extra.size),
                        lifted_side=side, rhs=float(pb.rows[0].rhs[0]), coarse_rhs=float(pc.rows[0].rhs[0])))
        wit = None
        if args.wit == 'coarse':      # the witness rule applied on the coarse level, lifted (16 children per key)
            K = xp.unique(xp.concatenate(CAPTURED)) if CAPTURED else xp.zeros(0, dtype=xp.int64); nc2 = len(pc.b)
            wit = (mad[K // nc2][:, :, None].astype(xp.int64) * n + mbd[K % nc2][:, None, :]).ravel()
            rec[-1]['lifted_witness'] = int(wit.size)
        if args.start == 'dual' and level == args.levels:
            return dual_start(pb, pc, fsc, ma, mb, extra, lv, tol, deadline, wit)
        assert wit is None, "--wit coarse needs --start dual"
        del fsc
    return pipeline(pb, tol, deadline, extra)


t0 = time.monotonic(); deadline = t0 + args.cap; rec = []
ok, info, fs, phase1, log = solve(pb, args.tol, deadline, args.levels, rec); sync()
total = time.monotonic() - t0
fin = fs.stats(dense=True)
pt = fs.point()
tick = time.monotonic()
try:
    if gpu:
        from audit import evaluate_device
        audit = evaluate_device(pb, pt, None)
    else:
        audit = solver.common(pb, {k: (xp.asnumpy(v) if gpu else v) for k, v in pt.items()}, None)
except Exception as exc:
    audit = dict(eta_max=float('nan'), eta_p=float('nan'), eta_d=float('nan'), eta_g=float('nan'), error=repr(exc))
audit_s = time.monotonic() - tick
res = dict(engine=engine.__file__, input=args.input, device=args.device, knobs=args.knobs, switch=args.switch, tol=args.tol, coarse=rec,
           coarse_tol=args.coarse_tol, lift=args.lift, levels=args.levels, off=args.off, phase1=phase1, stage=info,
           certified=bool(ok), total_seconds=total, coarse_seconds=sum(r['coarse_seconds'] for r in rec[-1:]),
           internal={k: float(fin[k]) for k in ('eta_max', 'eta_p', 'eta_d', 'eta_g', 'pobj', 'dobj')},
           audit={k: float(audit[k]) for k in ('eta_max', 'eta_p', 'eta_d', 'eta_g') if k in audit}, audit_seconds=audit_s,
           newton=sum(r['newton'] for r in log), pcg=sum(r['pcg'] for r in log))
atomic(out / 'result.json', res); atomic(out / 'trace.json', log)
print(json.dumps(dict(certified=res['certified'], total=round(total, 2), coarse=round(res['coarse_seconds'], 2),
                      p1=round(phase1['seconds'], 2), steps=info.get('steps'), newton=res['newton'], pcg=res['pcg'],
                      nF0=info['nF0'], nF=info.get('nF'), internal=fin['eta_max'], audit=res['audit'].get('eta_max'),
                      stop=info.get('stop'), rec=rec)), flush=True)
