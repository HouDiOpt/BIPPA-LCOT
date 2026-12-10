"""Phase I (fused kernels) -> engine.FreeSet (joint BPPA, Schur-Newton) -> certified tol.

Usage: lcot2d.py PACKAGE INPUT_DIR DEVICE OUT [--switch 1e-3] [--tol 1e-8] [--cap 900] [knob=value ...]
Charged: everything after the engine build (Phase I, point, screen, free-set steps, certificate).
The benchmark evaluator (audit.evaluate_device / solver.common) audits the returned point (excluded).
"""
import argparse, ast, json, sys, time
from pathlib import Path
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('package'); ap.add_argument('input'); ap.add_argument('device'); ap.add_argument('out')
ap.add_argument('--switch', type=float, default=1e-3); ap.add_argument('--tol', type=float, default=1e-8)
ap.add_argument('--cap', type=float, default=900.); ap.add_argument('knobs', nargs='*')
ap.add_argument('--grid2d', action='store_true', help='BIPPA-2D: grid route for plain OT on two equal grids')
args = ap.parse_args()
if args.grid2d:
    import gridot; gridot.ENABLED = True
sys.path.insert(0, args.package); sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap
from bootstrap import load, atomic
import solver
from phase1 import make, prepare
from unified_rule import residual_pair
from balance_stats import balance as balance_statistics
from centring import original
import engine_unbounded as engine
for kv in args.knobs:
    k, v = kv.split('='); setattr(engine, k, type(getattr(engine, k))(ast.literal_eval(v)))

out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
pb = load(Path(args.input)); gpu = args.device == 'gpu'
# Charge exact duplicate aggregation and certify the expanded solution in original coordinates.
DUP_RECHECKS = 2   # duplicate-reduced route: continuations after a failed certificate on the original instance
red = None; dup_info = None
import dup
tp = time.monotonic(); det = dup.detect(pb)
if det is not None:
    red = dup.Reduced(pb, *det); pb_orig = pb; pb = red.red
    dup_info = dict(shape=list(pb_orig.shape), reduced=list(pb.shape))
pre_s = time.monotonic() - tp
dup_info = dict(dup_info or dict(shape=list(pb.shape), reduced=None), seconds=pre_s)
if gpu:
    import cupy as cp
    cp.get_default_memory_pool().set_limit(size=21_000_000_000); cp.zeros(1).sum(); xp = cp
else: xp = np
sync = (lambda: cp.cuda.Device().synchronize()) if gpu else (lambda: None)
prepare(args.device)
import otfast; otfast.warm(gpu) if otfast.enabled() else None      # ot-fast: kernels compiled before the clock
import simd_p1; simd_p1.lib() if simd_p1.enabled() else None   # load/compile the SIMD kernels before the clock
import side_fast; side_fast._libn()                              # R > 4 side-row kernels (sidefn.cpp), before the clock
(__import__('gfuse')._dk() if gpu and __import__('simd_p1').enabled() else None)   # JIT of the fused aggregation kernels before the clock
rescue = None; t0 = None   # Phase I retry: attempt 1 only after a failed attempt 0
for attempt in (0, 1):
    en, cfg, route = make(pb, args.device)
    import start_rule; start_rule.install(en, route)          # shared Phase-I start and balance rule
    fast = getattr(en, 'fast_side', None)
    def stats():
        if fast is not None: return fast.stats()
        with original(en): return balance_statistics(en, route, None)
    if attempt: cfg['beta_min'] = cfg['beta_max'] = en.cfg['beta_min'] = en.cfg['beta_max'] = float(cfg['beta0'])   # Retry: fixed rho
    if t0 is None: t0 = time.monotonic(); deadline = t0 + args.cap
    def export():
        with original(en):
            if gpu:
                from audit import device_point
                return device_point(pb, en, route)
            return en.point(pb) if route == 'separable' else en.point()
    GRIDC = {}
    def reuse_now():
        if getattr(en, 'ot_grid', False) and not gpu:               # BIPPA-2D: dense model cost from the grid (bitwise = devgen)
            if 'grid_cost' not in GRIDC:
                import gridot; GRIDC['grid_cost'] = gridot.dense_cost(pb, gridot.grid_of(pb), xp)
            r = GRIDC['grid_cost']
            if r is not None: return (r[0], r[1], None)
        if getattr(en.k, 'ot_fast', None) is not None:              # ot-fast: the Phase-I cost array is the model's (same scaling)
            return (en.k.C, float(en.objective_scale), None)
        if fast is not None and pb.cost.kind != 'outer':
            return (fast.C, float(en.objective_scale), getattr(fast, 'D', None) if getattr(fast, 'kind', '') == 'scalar' else None)
        return None
    # switch gate : eta <= --switch arms it; switch at the first iteration whose sampled screen
    # fraction (engine.screen_fraction) is <= GATE_F, or at eta <= SWITCH_MIN
    ev = stats(); en.last_pair = residual_pair(ev, cfg); best = []; reason = None; point = None; model = None; rounds = []
    armed = None    # best armed point (eta, point, rho): used when Phase I stalls after arming
    while time.monotonic() < deadline:
        try: en.step(deadline)
        except RuntimeError as err:      # Retry: a side-row root failed
            if attempt or route == 'separable': raise
            reason = 'side root failed: %s' % err; break
        ev = stats(); sync()
        best.append(min(ev['eta_max'], best[-1]) if best else ev['eta_max'])
        if ev['eta_max'] <= args.switch:
            if model is None: model = engine.Model(pb, xp, reuse_now())
            pt_ = export(); f_ = engine.screen_fraction(model, pt_); rounds.append(dict(it=en.it, eta=float(ev['eta_max']), fraction=f_))
            rho_ = en.eps if route == 'separable' else en.rho
            flat = engine.GATE_WIN and len(rounds) >= engine.GATE_WIN and f_ > engine.GATE_FLAT * rounds[-engine.GATE_WIN]['fraction']
            if f_ <= engine.GATE_F or ev['eta_max'] <= engine.SWITCH_MIN or flat:
                point = pt_; reason = 'switch' if not flat else 'switch (flat screen)'; break
            if armed is None or ev['eta_max'] < armed[0]: armed = (float(ev['eta_max']), pt_, rho_)
            del pt_
            if gpu: cp.get_default_memory_pool().free_all_blocks()
        if len(best) > 50 and best[-1] > .5 * best[-51]: reason = 'no progress'; break
        en.adapt(ev)
    floor = (not attempt and route != 'separable' and reason == 'no progress' and point is None and not (armed is not None and armed[0] < ev['eta_max'])
             and float(en.rho) <= float(en.cfg['beta_min']) * (1 + 1e-12))   # Retry when Phase I stalls at the rho floor
    if reason is not None and (reason.startswith('side root failed') or floor):
        rescue = dict(reason=reason if not floor else 'no progress at the rho floor', iterations=en.it, rho=float(en.rho), seconds=time.monotonic() - t0)
        if floor: rescue['eta'] = float(ev['eta_max'])
        del en, fast
        if gpu: cp.get_default_memory_pool().free_all_blocks()
        continue
    t1 = time.monotonic()
    rho0 = en.eps if route == 'separable' else en.rho
    if point is None and armed is not None and armed[0] < ev['eta_max']:
        point, rho0 = armed[1], armed[2]; reason = (reason or 'stop') + ' -> best armed point'      # Phase I worsened after arming
    if point is None: point = export()
    armed = None
    reuse = reuse_now()
    if fast is not None:
        for key in ('CT', 'E', 'ET', 'rs', 'col'):
            if hasattr(fast, key): setattr(fast, key, None)
        if reuse is None:
            fast.C = None; fast.D = None; fast.k.C = None; fast.k.operator_cache34 = None
    phase1 = dict(start_rule=__import__('start_rule').INFO, route=route, iterations=en.it, seconds=t1 - t0, eta=float(ev['eta_max']), reason=reason, rho=float(rho0), switch_rounds=rounds)
    if rescue is not None: phase1['rescue'] = rescue
    if getattr(en.k, 'ot_fast', None) is not None: en.k.ot_fast.release(); en.point = None   # ot-fast: free K, break the cycle
    del en, fast
    if gpu: cp.get_default_memory_pool().free_all_blocks()
    if model is None: model = engine.Model(pb, xp, reuse)
    fs = engine.FreeSet(model, point, rho0, gpu); del point
    log = []
    ok, info = engine.run(fs, args.tol, deadline, log); sync()
    if red is None:
        total = time.monotonic() - t0 + pre_s
        fin = fs.stats(dense=True)
        pt = fs.point()
    else:
        # expand to the original instance and certify there (dense FP64, charged)
        # The certificate is taken on the original instance. If it fails, the reduced stage continues from its current
        # point with a tighter tolerance (at most DUP_RECHECKS times), then certifies again.
        tol_red = args.tol
        for rc in range(DUP_RECHECKS + 1):
            pt = red.expand(fs.point(), xp)
            fin = dup.certificate(engine.Model(pb_orig, xp), pt); ok = fin['eta_max'] <= args.tol; sync()
            if ok or rc == DUP_RECHECKS or time.monotonic() > deadline: break
            tol_red *= 0.5 * args.tol / fin['eta_max']; del pt
            ok_r, info_r = engine.run(fs, tol_red, deadline, log); sync()
            info.setdefault('dup_rechecks', []).append(dict(eta_original=float(fin['eta_max']), tol_reduced=tol_red, stop=info_r.get('stop'), steps=info_r.get('steps')))
            if info_r.get('steps') is not None: info['steps'] = info_r['steps']
        del fs, model
        if gpu: cp.get_default_memory_pool().free_all_blocks()
        total = time.monotonic() - t0 + pre_s
    if ok or attempt or route == 'separable' or time.monotonic() >= deadline: break
    rescue = dict(reason='not certified (%s)' % info.get('stop'), phase1_reason=phase1['reason'], iterations=phase1['iterations'],
                  eta=phase1['eta'], rho=phase1['rho'], reduced_eta=float(fin['eta_max']), seconds=time.monotonic() - t0)
    if red is None: del fs, model
    del pt, fin
    if gpu: cp.get_default_memory_pool().free_all_blocks()
if red is not None: pb = pb_orig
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
res = dict(input=args.input, device=args.device, knobs=args.knobs, switch=args.switch, tol=args.tol, phase1=phase1, stage=info,
           certified=bool(ok), total_seconds=total, stage_seconds=total - (t1 - t0),
           internal={k: float(fin[k]) for k in ('eta_max', 'eta_p', 'eta_d', 'eta_g', 'pobj', 'dobj')},
           audit={k: float(audit[k]) for k in ('eta_max', 'eta_p', 'eta_d', 'eta_g') if k in audit}, audit_seconds=audit_s,
           newton=sum(r['newton'] for r in log), pcg=sum(r['pcg'] for r in log), kernel_seconds=dict(engine.KTIMES), dup=dup_info)
atomic(out / 'result.json', res); atomic(out / 'trace.json', log)
print(json.dumps(dict(certified=res['certified'], total=round(total, 2), p1=round(phase1['seconds'], 2), steps=info.get('steps'),
                      newton=res['newton'], pcg=res['pcg'], nF0=info['nF0'], nF=info.get('nF'), internal=fin['eta_max'],
                      audit=res['audit'].get('eta_max'), stop=info.get('stop'), times={k: round(v, 2) for k, v in info.get('times', {}).items()})), flush=True)
