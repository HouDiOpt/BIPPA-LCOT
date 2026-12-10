"""Run a single BIPPA benchmark attempt in a fresh interpreter.

Usage: ours_formal_run.py MODE DRIVER PACKAGE INPUT_DIR DEVICE TOL LIMIT OUT [ENGINE]

The selected driver runs with the requested tolerance and time limit. The
bounded, unbounded, and coarse-to-fine routes charge all work after problem
loading, including the engine build. For the unbounded route, engine build
time is added to the driver timer. The unbounded and coarse-to-fine routes
save the resulting point for a separate FP64 evaluation. Point output and
evaluation are outside the charged time.

With the dispatcher, the charged time starts before imports and includes
problem loading and kernel initialization. The driver's own audit and
post-solve writes are excluded. Setup time is reported as the difference
between the charged time and the driver's total.
"""
import time
T_PROC0 = time.monotonic()    # mode run: the charged total starts here (interpreter up, before any package import)
import json, os, runpy, sys, traceback
from pathlib import Path
argv = sys.argv; extra = []
if '--driver-args' in argv:      # Extra driver options (BIPPA-2D: --grid2d), appended to the inner driver's argv
    k = argv.index('--driver-args'); extra = argv[k + 1:]; argv = argv[:k]
mode, driver, package, root, device, tol, limit, out = argv[1:9]
engine_name = argv[9] if len(argv) > 9 else None
out = Path(out); out.mkdir(parents=True, exist_ok=True)
meta = dict(driver_args=extra, mode=mode, driver=driver, package=package, engine_binding=engine_name, device=device, tol=float(tol), limit=float(limit), pid=os.getpid(),
            make_seconds=[])


def dump(path, v):
    t = Path(str(path) + '.tmp'); t.write_text(json.dumps(v, indent=1, default=str)); os.replace(t, path)


def save_point(pt):
    import numpy as np
    try:
        import cupy as cp
        conv = lambda v: cp.asnumpy(v) if isinstance(v, cp.ndarray) else v
    except ImportError:
        conv = lambda v: v
    t = time.monotonic()
    P = pt['P']; arrays = dict(alpha=np.asarray(conv(pt['alpha'])), beta=np.asarray(conv(pt['beta'])))
    if pt.get('lambdas') is not None and np.size(conv(pt['lambdas'])):
        arrays['lambdas'] = np.asarray(conv(pt['lambdas']))
    for i, v in enumerate(pt.get('w') or []):
        arrays[f'w{i}'] = np.asarray(conv(v))
    if hasattr(P, 'bits'):
        arrays.update(kind=np.array('packed'), capacity=np.array(P.capacity), bits=conv(P.bits), keys=conv(P.keys),
                      values=conv(P.values))
    elif hasattr(P, 'tocsr'):
        P = P.tocsr()
        if hasattr(P, 'get'):
            P = P.get()
        arrays.update(kind=np.array('csr'), data=P.data, indices=P.indices, indptr=P.indptr, shape=np.array(P.shape))
    else:
        arrays.update(kind=np.array('dense'), P=np.asarray(conv(P)))
    np.savez(out / 'point.npz', **arrays)
    meta['point_write_seconds'] = time.monotonic() - t; meta['nw'] = len(pt.get('w') or [])


try:
    sys.path.insert(0, package)
    import bootstrap  # noqa: F401  (package path setup, as in the drivers)
    if mode in ('lcot2', 'lcot2d'):
        import phase1
        make0 = phase1.make

        def make(*a, **k):
            t = time.monotonic(); r = make0(*a, **k); meta['make_seconds'].append(time.monotonic() - t); return r
        phase1.make = make
    inner = {}
    if mode == 'run':      # Record input reads inside the charged total.
        _ld = bootstrap.load; meta['input_load_seconds'] = []

        def load(*a, **k):
            t = time.monotonic(); r = _ld(*a, **k); meta['input_load_seconds'].append(time.monotonic() - t); return r
        bootstrap.load = load
        _rp = runpy.run_path

        def run_path(path, *a, **k):          # run.py's dispatch call: keep the inner driver's globals
            g = _rp(path, *a, **k)
            if str(path) != driver:
                inner.update(path=str(path), g=g)
            return g
        runpy.run_path = run_path
    if mode == 'c2f' and engine_name:
        import importlib
        sys.modules['engine_lcot2'] = importlib.import_module(engine_name)
    if mode == 'run':
        sys.argv = [driver, root, device, str(out / 'run'), '--tol', tol, '--cap', limit] + extra
    else:
        sys.argv = [driver, package, root, device, str(out / 'run'), '--tol', tol, '--cap', limit] + extra
    t = time.monotonic()
    g = runpy.run_path(driver, run_name='__main__')
    t_ret = time.monotonic()
    meta['driver_wall_seconds'] = t_ret - t
    if mode == 'run':
        meta['inner_driver'] = inner.get('path'); meta['wall_from_process_start'] = t_ret - T_PROC0
        meta['pre_driver_seconds'] = t - T_PROC0
        g = inner['g']
        mode_eff = {'run_cap.py': 'cap', 'c2f.py': 'c2f', 'lcot2d.py': 'lcot2d'}[Path(inner['path']).name]
        meta['inner_mode'] = mode_eff
    else:
        mode_eff = mode
    meta['engine_file'] = getattr(g.get('engine'), '__file__', None)
    import hashlib       # Record MD5 checksums for the driver, engine and initialization rule.
    md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest() if p else None
    sr = getattr(sys.modules.get('start_rule'), '__file__', None)
    if mode == 'run':
        meta['loaded_inner_driver'] = dict(file=meta['inner_driver'], md5=md5(meta['inner_driver']))
    p1 = getattr(sys.modules.get('phase1'), '__file__', None)
    meta['loaded'] = dict(driver=driver, driver_md5=md5(driver), engine_file=meta['engine_file'], engine_md5=md5(meta['engine_file']),
                          start_rule_file=sr, start_rule_md5=md5(sr), phase1_file=p1, phase1_md5=md5(p1))
    res = json.loads((out / 'run' / 'result.json').read_text())
    meta['result'] = {k: v for k, v in res.items() if not isinstance(v, (list,)) or k in ('knobs',)}
    meta['charged_seconds'] = float(res['total_seconds']) + (sum(meta['make_seconds']) if mode in ('lcot2', 'lcot2d') else 0.0)
    if mode == 'run':
        post = float(res.get('audit_seconds') or 0.0) + float(res.get('point_save_seconds') or 0.0)
        meta['post_clock_excluded_seconds'] = post
        meta['charged_seconds'] = meta['wall_from_process_start'] - post
        meta['setup_seconds'] = meta['charged_seconds'] - float(res['total_seconds'])
    if mode_eff == 'cap':
        meta['point'] = str(out / 'run' / 'point.npz') if (out / 'run' / 'point.npz').exists() else None
    else:
        save_point(g['pt']); meta['point'] = str(out / 'point.npz')
except BaseException as exc:      # SystemExit from a driver included
    meta.update(error=repr(exc), traceback=traceback.format_exc())
dump(out / 'meta.json', meta)
