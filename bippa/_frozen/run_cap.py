"""Bounded Phase I, two-sided screening, and reduced BPPA with Schur–Newton steps.
-> certified tol by the internal dense certificate. The returned point is written in the benchmark's packed format
and audited by the benchmark evaluator in a separate process (bench_audit.py, excluded from the charged time).

Usage: run_cap.py PACKAGE INPUT_DIR DEVICE OUT [--switch 1e-3] [--tol 1e-8] [--cap 900] [knob=value ...]
Charged: everything after the problem load (Phase I build and steps, point, screen, free-set steps, certificate).
"""
import argparse, ast, json, subprocess, sys, time
from pathlib import Path
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('package'); ap.add_argument('input'); ap.add_argument('device'); ap.add_argument('out')
ap.add_argument('--switch', type=float, default=1e-3); ap.add_argument('--tol', type=float, default=1e-8)
ap.add_argument('--cap', type=float, default=900.); ap.add_argument('--no-audit', action='store_true')

ap.add_argument('knobs', nargs='*')
args = ap.parse_args()
HERE = Path(__file__).resolve().parent
sys.path.insert(0, args.package); sys.path.insert(0, str(HERE))
import bootstrap
from bootstrap import load, atomic
import importlib.util as _ilu                     # Load the bounded Phase I settings.
_spec = _ilu.spec_from_file_location('phase1', str(HERE / 'phase1_cap.py')); _p1 = _ilu.module_from_spec(_spec)
sys.modules['phase1'] = _p1; _spec.loader.exec_module(_p1)
from phase1 import make, prepare
from unified_rule import residual_pair
from balance_stats import balance as balance_statistics
from centring import original
import engine_cap as engine
for kv in args.knobs:
    k, v = kv.split('='); setattr(engine, k, type(getattr(engine, k))(ast.literal_eval(v)))

out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
pb = load(Path(args.input)); gpu = args.device == 'gpu'
# Aggregate identical rows and columns, then expand and certify in original coordinates.
red = None; dup_info = None
import dupb
tp = time.monotonic(); det = dupb.detect(pb)
if det is not None:
    red = dupb.reduced(pb, *det); pb_orig = pb; pb = red.red
    dup_info = dict(shape=list(pb_orig.shape), reduced=list(pb.shape))
pre_s = time.monotonic() - tp
dup_info = dict(dup_info or dict(shape=list(pb.shape), reduced=None), seconds=pre_s)
if gpu:
    import cupy as cp
    cp.get_default_memory_pool().set_limit(size=21_000_000_000); cp.zeros(1).sum(); xp = cp
else: xp = np
sync = (lambda: cp.cuda.Device().synchronize()) if gpu else (lambda: None)
prepare(args.device)
import simd_p1; simd_p1.lib() if simd_p1.enabled() else None   # load/compile the SIMD kernels before the clock
import side_fast; side_fast._libn()                              # R > 4 side-row kernels (sidefn.cpp), before the clock
# procedural uniform_pcg64 side rows on the GPU (no m x n coefficient array; bitwise numpy values)
proc = gpu and any(r.kind == 'cost' and r.data['cost']['kind'] == 'uniform_pcg64' for r in pb.rows)
if proc:
    import procedural_rows; procedural_rows.install_phase1(pb)
def with_rows(rz):
    return (rz[0], rz[1], procedural_rows.engine_rows(pb, xp)) if proc and rz is not None else rz
def phase1_rows(en_):
    """the scalar side rows Phase I already holds in original units (gside raw rows or the generic
    operator cache), in engine order; None where a row is not held or differs from Cost.block (checked bitwise on
    three rows). Avoids regenerating every dense side row for the engine model."""
    from lcot_bench.model import Cost
    k_ = getattr(en_, 'k', None); raw = getattr(k_, 'gside_raw', None) or getattr(k_, 'operator_cache34', None)
    if raw is None: return None
    out = []; m_ = pb.shape[0]
    for j, r in enumerate(pb.rows):
        if r.kind == 'rowwise': continue
        M = raw[j] if j < len(raw) else None
        ok = r.kind == 'cost' and isinstance(M, xp.ndarray) and tuple(M.shape) == tuple(pb.shape) and r.data['cost']['kind'] != 'outer'
        if ok:
            c = Cost(**r.data['cost'])
            ok = all(bool((engine._h(M[i:i + 1]) == c.block(i, i + 1)).all()) for i in (0, m_ // 2, m_ - 1))
        out.append(M if ok else None)
    return out if any(x is not None for x in out) else None
(__import__("gfuse")._kern() if gpu and __import__("simd_p1").enabled() else None)   # JIT of the fused GPU kernels before the clock
engine._kern(xp)                   # compile / load the CUDA or C++ kernels before the clock starts (JIT excluded)
t0 = time.monotonic(); deadline = t0 + args.cap
rescue = None   # Phase I retry: attempt 1 only after a failed attempt 0
for attempt in (0, 1):
    en, cfg, route = make(pb, args.device)
    cfg['balance_dual'] = en.cfg['balance_dual'] = 'gap'   # Phase I step balance on (eta_p, max(eta_d, eta_g))
    import side_cap
    fused_side = side_cap.install(en)   # fused kernel for the row-wise side update
    import gside                                                          # CPU generic multi-row route: fused side dual + cached q block
    fused_generic = gside.install(en)
    if proc:                                   # GPU generic route, procedural rows: fused side dual + cached q block
        import gsideg; fused_generic = gsideg.install(en, pb)
    sync(); t_make = time.monotonic() - t0
    import stats_cap
    fused_stats = not gpu and stats_cap.applies(en)   # CPU: fused C++ ports of the same statistics
    if fused_stats: stats_cap.install_kstats(en)
    import simd_p1; simd_installed = simd_p1.install(en, route)   # SIMD FP64 early-step kernels (CPU; LCOT_SIMD=0 off)
    import start_rule; start_rule.install(en, route)          # shared Phase-I start and balance rule
    if attempt: cfg['beta_min'] = cfg['beta_max'] = en.cfg['beta_min'] = en.cfg['beta_max'] = float(cfg['beta0'])   # Retry: fixed rho
    def stats():
        with original(en):
            if fused_stats and route == 'vector' and stats_cap.applies(en): return {k_: v_ for k_, v_ in stats_cap.observe(en).items()
                                                                                 if k_ in ('pobj', 'dobj', 'eta_p', 'eta_d', 'eta_g', 'eta_max', 'complementarity_l2')}
            return balance_statistics(en, route, None)
    ev = stats(); en.last_pair = residual_pair(ev, cfg); best = []; reason = None
    # switch gate : eta <= --switch arms it; then switch at the first iteration whose
    # sampled screen fraction is <= GATE_F, or at eta <= SWITCH_MIN. Second condition: the estimated free set must fit
    # the device (engine.free_budget); while it does not, Phase I continues (floor 1e-7).
    model = None; rounds = []
    def export():
        with original(en):
            if gpu:
                # P and the multipliers only (audit.device_point also builds Theta from a host-regenerated cost; not needed here)
                m_ = pb.shape[0]; sc = en.objective_scale
                P = en.k.gfuse_plan(en.q) if hasattr(en.k, 'gfuse_plan') else None   # one fused launch
                if P is not None: return dict(P=P, alpha=en.a * sc, beta=en.b * sc, w=[v * sc for v in en.w])
                P = cp.empty(pb.shape)
                for s_ in range(0, m_, 128):
                    e_ = min(s_ + 128, m_); rs = slice(s_, e_); P[rs] = en.k.recover(en.k.qblock(en.q, rs, slice(None)), rs, slice(None))
                return dict(P=P, alpha=en.a * sc, beta=en.b * sc, w=[v * sc for v in en.w])
            return en.point()
    def gate_fraction():
        nonlocal_model = model
        with original(en):
            sc = en.objective_scale; cm = nonlocal_model.cmax
            A = en.a * sc / cm; B = en.b * sc / cm
            XR = (en.w[nonlocal_model.rw['owner']] * sc).ravel() / cm if nonlocal_model.rw is not None else xp.zeros(pb.shape[0])
            W = np.array([float(engine._h(xp.asarray(en.w[u['owner']])).ravel()[0]) for u in nonlocal_model.scal]) * sc / cm
            rp = lambda s_, e_: en.k.recover(en.k.qblock(en.q, slice(s_, e_), slice(None)), slice(s_, e_), slice(None))
            return engine.screen_fraction(nonlocal_model, A, B, XR, W, rp)
    mn = pb.shape[0] * pb.shape[1]; armed = None
    while time.monotonic() < deadline:
        try: en.step(deadline)
        except RuntimeError as err:      # Retry: a side-row root failed
            if attempt: raise
            reason = 'side root failed: %s' % err; break
        ev = stats(); sync()
        best.append(min(ev['eta_max'], best[-1]) if best else ev['eta_max'])
        if len(best) > 50 and best[-1] > .5 * best[-51]: reason = 'no progress'; break
        if ev['eta_max'] <= args.switch:
            if model is None:
                C = getattr(en.k, 'C', None); rz = None
                if C is not None and getattr(C, 'shape', None) == tuple(pb.shape):
                    scale = float(en.k.scale); blk = np.asarray(pb.cost.block(0, 2)) / scale
                    if np.allclose(blk, engine._h(C[:2]), rtol=1e-13, atol=1e-15): rz = (C, scale, None if proc else phase1_rows(en))
                model = engine.Model(pb, xp, with_rows(rz)); del C, rz
            f = gate_fraction(); budget = engine.free_budget(xp, gpu)
            fits = budget is None or f * mn <= budget
            # flat screen : the sampled fraction fell by less than (1 - GATE_FLAT) over the last GATE_WIN checks
            flat = len(rounds) >= engine.GATE_WIN and f >= engine.GATE_FLAT * rounds[-engine.GATE_WIN]['fraction']
            rounds.append(dict(it=en.it, eta=float(ev['eta_max']), fraction=f, budget=budget, flat=bool(flat)))
            if (f <= engine.GATE_F or ev['eta_max'] <= engine.SWITCH_MIN or flat) and fits or ev['eta_max'] <= 1e-7: reason = 'switch'; break
            if len(best) > engine.ARM_KEEP and (armed is None or ev['eta_max'] < armed[0]):   # best armed point (restored if Phase I stops later
                # at a worse eta); kept only from iteration ARM_KEEP on, since the no-progress stop needs more than 50 iterations
                armed = None; armed = (float(ev['eta_max']), export(), en.rho)
        en.adapt(ev)
    floor = (not attempt and reason == 'no progress' and not (armed is not None and float(ev['eta_max']) > armed[0])
             and float(en.rho) <= float(en.cfg['beta_min']) * (1 + 1e-12))   # Retry when Phase I stalls at the rho floor
    if reason is not None and (reason.startswith('side root failed') or floor):
        rescue = dict(reason=reason if not floor else 'no progress at the rho floor', iterations=en.it, rho=float(en.rho), seconds=time.monotonic() - t0)
        if floor: rescue['eta'] = float(ev['eta_max'])
        if proc: __import__('gsideg').release(en)
        en.k.C = None; armed = None; model = None; del en
        __import__('gc').collect()
        if gpu: cp.get_default_memory_pool().free_all_blocks()
        continue
    if reason != 'switch' and armed is not None and float(ev['eta_max']) > armed[0]:
        ev = dict(ev, eta_max=armed[0]); reason = (reason or 'deadline') + ', best armed point'; point, rho0 = armed[1], armed[2]
    else:
        point = export(); rho0 = en.rho
    armed = None
    t1 = time.monotonic()
    # reuse the Phase-I cost (normalised by the kernel scale) instead of regenerating it
    C = getattr(en.k, 'C', None) if model is None else None; reuse = None
    if C is not None and getattr(C, 'shape', None) == tuple(pb.shape):
        scale = float(en.k.scale); blk = np.asarray(pb.cost.block(0, 2)) / scale
        if np.allclose(blk, engine._h(C[:2]), rtol=1e-13, atol=1e-15): reuse = (C, scale, None if proc else phase1_rows(en))
    phase1 = dict(route=route, iterations=en.it, seconds=t1 - t0, build_seconds=t_make, eta=float(ev['eta_max']), reason=reason, rho=float(rho0),
                  cost_reused=reuse is not None or model is not None, fused_side=fused_side, fused_stats=fused_stats, switch_rounds=rounds,
                  start_rule=__import__('start_rule').INFO, simd=simd_installed,
                  side_seconds=getattr(en.side, 'fused_times', {}).get('seconds'), fused_generic=fused_generic, gside_times=dict(gside.TIMES), gsideg_times=dict(__import__('gsideg').TIMES) if proc else None)
    if rescue is not None: phase1['rescue'] = rescue
    if proc: __import__('gsideg').release(en)                             # drop the cached G (8 m n bytes) before the stage
    en.k.C = None; del en
    import gc; gc.collect()
    if gpu: cp.get_default_memory_pool().free_all_blocks()
    if model is None: model = engine.Model(pb, xp, with_rows(reuse))
    del C, reuse
    sync(); PT = dict(pre_stage=time.monotonic() - t1); _t = time.monotonic()
    fs = engine.FreeSet(model, point, rho0, gpu); del point
    sync(); PT['freeset'] = time.monotonic() - _t; _t = time.monotonic()
    log = []
    ok, info = engine.run(fs, args.tol, deadline, log); sync(); PT['run'] = time.monotonic() - _t; _t = time.monotonic()
    if red is None:
        total = time.monotonic() - t0 + pre_s; fin = fs.stats(dense=True)
    else:
        pt = red.expand(dict(fs.point(), z=None, lambdas=None), xp); fin = dupb.certificate(engine.Model(pb_orig, xp), pt); ok = fin['eta_max'] <= args.tol; sync()
        total = time.monotonic() - t0 + pre_s
    if ok or attempt or time.monotonic() >= deadline: break
    rescue = dict(reason='not certified (%s)' % info.get('stop'), phase1_reason=phase1['reason'], iterations=phase1['iterations'],
                  eta=phase1['eta'], rho=phase1['rho'], reduced_eta=float(fin['eta_max']), seconds=time.monotonic() - t0)
    del fs, model, fin
    if red is not None: del pt
    if gpu: cp.get_default_memory_pool().free_all_blocks()
tick = time.monotonic()
if red is not None:
    np.savez(out / 'point.npz', kind='dense', P=engine._h(pt['P']), alpha=engine._h(pt['alpha']), beta=engine._h(pt['beta']),
             **{'w%d' % i: engine._h(xp.asarray(v)) for i, v in enumerate(pt['w'])}); del pt
else:
    np.savez(out / 'point.npz', **fs.packed())
save_s = time.monotonic() - tick
res = dict(input=args.input, device=args.device, knobs=args.knobs, switch=args.switch, tol=args.tol, phase1=phase1, stage=info,
           certified=bool(ok), total_seconds=total, total_after_build_seconds=total - t_make, stage_seconds=total - (t1 - t0), point_save_seconds=save_s,
           internal={k: float(fin[k]) for k in ('eta_max', 'eta_p', 'eta_d', 'eta_g', 'pobj', 'dobj')},
           free_fraction=fs.nF / (fs.m * fs.n), upper_fraction=fs.nW / (fs.m * fs.n), redundant_bound=None,
           newton=sum(r['newton'] for r in log), pcg=sum(r['pcg'] for r in log), kernel_seconds=dict(engine.KTIMES), dup=dup_info,
           phase_times=PT)
del fs, model
if gpu: cp.get_default_memory_pool().free_all_blocks()
if not args.no_audit:
    tick = time.monotonic()
    pr = subprocess.run([sys.executable, str(HERE / 'bench_audit.py'), args.input, str(out / 'point.npz')], capture_output=True, text=True)
    try: res['audit'] = json.loads(pr.stdout.strip().splitlines()[-1])
    except Exception: res['audit'] = dict(error=(pr.stdout + pr.stderr)[-1500:])
    res['audit_seconds'] = time.monotonic() - tick
atomic(out / 'result.json', res); atomic(out / 'trace.json', log)
print(json.dumps(dict(certified=res['certified'], total=round(total, 2), build=round(t_make, 2), p1=round(phase1['seconds'], 2), p1_it=phase1['iterations'],
                      steps=info.get('steps'), newton=res['newton'], pcg=res['pcg'], nF0=info['nF0'], nW0=info['nW0'], nF=info.get('nF'),
                      fracF=res['free_fraction'], fracW=res['upper_fraction'], internal=fin['eta_max'],
                      audit=res.get('audit', {}).get('eta_max'), stop=info.get('stop'),
                      times={k: round(v, 2) for k, v in info.get('times', {}).items()})), flush=True)
