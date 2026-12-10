"""Structured grid comparators for class A.

Same contract as ot_methods.py: each adapter returns the adapters.py metadata dict with 'solution' = (P, alpha, beta) in
the evaluator convention raw = C + alpha + beta (alpha = -f, beta = -g). The solver's own
tolerance is set to tol; one CPU thread (GPU methods: one CPU helper thread).
  badmm2d_cpu  BADMM-2D CPU, structured UnifiedSolver backend (ot/worker_struct_cpu.jl)
  badmm2d_gpu  BADMM-2D GPU, structured solver in FormalGPU.jl (ot/worker_struct_gpu.jl)
  hot_cpu      HOT CPU, author HOT_Solver.py sha b477730b + the paper's returned-plan full gate (ot/hot_struct_cpu.py)
Reported time includes grid input, model setup, the solve and point extraction.
"""
import json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
from ot_methods import JULIA, OT, badmm_env

HOT_PY = os.environ.get('BIPPA_PYTHON_HOT', sys.executable)



def _src():
    return Path(os.environ['LCOT_INPUT']).parent / 'badmm'


def _run(cmd, env, work, limit):
    t = time.monotonic()
    try:
        with (work / 'log.txt').open('w') as f:
            rc = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=limit + 120).returncode
        return rc, time.monotonic() - t
    except subprocess.TimeoutExpired:
        return None, time.monotonic() - t


def badmm2d(pb, method, tol, limit, out, tag, data=None):
    src = _src(); work = out / f'{method}_{tag}'; work.mkdir(parents=True, exist_ok=True)
    L = json.loads((src / 'manifest.json').read_text())['L']
    gpu = method == 'badmm2d_gpu'; dev = 'gpu' if gpu else 'cpu'
    policy = 'fixed' if tol <= 1e-8 else 'adaptive'
    env = dict(os.environ, JULIA_NUM_THREADS='1', BADMM_POLICY=policy,
               OT_LIMIT=repr(max(.01, float(limit) - (2.0 if gpu else 30.0))))
    badmm_env(env, gpu=gpu)
    if gpu:
        env.pop('LD_LIBRARY_PATH', None)
    cmd = [JULIA, '--startup-file=no', '--threads=1', f'--project={OT / ("env_" + dev)}', str(OT / f'worker_struct_{dev}.jl'),
           str(src), str(work), 'r', repr(tol), str(L)]
    version = 'BADMM-2D ' + ('GPU (FP32 exponentials)' if gpu else 'CPU (FP64)')
    rc, wall = _run(cmd, env, work, limit)
    if rc is None:
        return dict(native_status='timeout', solve_seconds=float(limit), limit_hit=True, call_wall_seconds=wall, solution=None, version=version, settings=dict(policy=policy))
    s = json.loads((work / 'r.solver.json').read_text())
    meta = dict(native_status=s['status'], solve_seconds=float(s['main_seconds']), limit_hit=s['status'] in ('time_limit', 'timelimit'),
                child_returncode=rc, call_wall_seconds=wall, iterations=s.get('iterations'), version=version, solver=s,
                time_scope='worker timed window (grid input + backend setup + solve + compact point)',
                settings=dict(tol=tol, policy=policy, rho0=0.1, relaxation=1.5, check='iteration 1 and every 5', screen='frozen 2-D dual screen',
                              exponentials='FP32 (mixed=true)' if gpu else 'FP64', threads=1))
    meta['iterate_at_limit'] = meta['limit_hit']
    if not all((work / f'r.{k}.bin').exists() for k in ('la', 'lb', 'alpha', 'beta')) or s.get('tau') is None:
        meta['solution'] = None; return meta
    la, lb, al, be = (np.fromfile(work / f'r.{k}.bin', '<f8') for k in ('la', 'lb', 'alpha', 'beta'))
    tau = float(s['tau']); C = data[2]
    P = np.empty_like(C)
    for i in range(0, C.shape[0], 256):
        P[i:i + 256] = np.exp(la[i:i + 256, None] + lb[None, :] - tau * C[i:i + 256])
    for k in ('la', 'lb', 'alpha', 'beta'):
        (work / f'r.{k}.bin').unlink()
    meta['solution'] = (P, -al, -be)
    return meta


def hot_cpu(pb, method, tol, limit, out, tag, data=None):
    src = _src(); work = out / f'hot_{tag}'; work.mkdir(parents=True, exist_ok=True)
    L = json.loads((src / 'manifest.json').read_text())['L']
    env = dict(os.environ, OT_LIMIT=repr(float(limit)))
    rc, wall = _run([HOT_PY, '-I', str(OT / 'hot_struct_cpu.py'), str(src), str(work), 'r', repr(tol), str(L)], env, work, limit)
    version = 'HOT author b477730b + full residual check (CPU, torch 2.6.0)'
    if rc is None:
        return dict(native_status='timeout', solve_seconds=float(limit), limit_hit=True, call_wall_seconds=wall, solution=None, version=version)
    s = json.loads((work / 'r.solver.json').read_text())
    meta = dict(native_status=s['status'], solve_seconds=float(s['main_seconds']), limit_hit=False, child_returncode=rc,
                call_wall_seconds=wall, iterations=s.get('iterations'), version=version, solver=s,
                time_scope='worker timed window (cost/model build through original-variable return)',
                settings=dict(tolerance=tol, max_iters=int(1e9), stop='native KKT <= tol and full returned-plan gate <= tol', threads=1))
    f = work / 'r.point.npz'
    if not f.exists():
        meta['solution'] = None; return meta
    rows = np.fromfile(src / 'rows.bin', dtype=np.int64); cols = np.fromfile(src / 'cols.bin', dtype=np.int64)
    with np.load(f) as z:
        r = np.searchsorted(rows, z['row']); c = np.searchsorted(cols, z['col'])
        assert np.all(rows[r] == z['row']) and np.all(cols[c] == z['col'])
        P = np.zeros((len(rows), len(cols))); np.add.at(P, (r, c), z['value'])
        al = z['alpha'].copy(); be = z['beta'].copy()
    f.unlink()
    meta['solution'] = (P, -al, -be)
    return meta


STRUCT_METHODS = dict(badmm2d_cpu=('cpu', badmm2d), badmm2d_gpu=('gpu', badmm2d), hot_cpu=('cpu', hot_cpu))


# ---------------------------------------------------------------- GPU methods (1 CPU helper thread)
HALO_PY = os.environ.get('BIPPA_PYTHON_HALO', sys.executable)
HELLO_PY = os.environ.get('BIPPA_PYTHON_HELLO', sys.executable)

GPU_SCRIPTS = dict(hot_gpu=(HOT_PY, 'hot_struct_gpu.py', 'HOT author b477730b GPU (torch 2.6.0+cu126)'),
                   halo=(HALO_PY, 'halo_struct_gpu.py', 'HALO 1671ae69 (cuPDLPx sm_86 rebuild)'),
                   hello=(HELLO_PY, 'hello_struct_gpu.py', 'HELLO native 25eb7d7c (torch 2.7.1+cu118)'))


def sparse_gpu(pb, method, tol, limit, out, tag, data=None):
    src = _src(); work = out / f'{method}_{tag}'; work.mkdir(parents=True, exist_ok=True)
    L = json.loads((src / 'manifest.json').read_text())['L']
    py, script, version = GPU_SCRIPTS[method]
    env = dict(os.environ, OT_LIMIT=repr(float(limit)), PYTHONNOUSERSITE='1')
    if method == 'halo' and 'BIPPA_HALO_PYTHONPATH' in env:
        env['PYTHONPATH'] = env['BIPPA_HALO_PYTHONPATH']
    rc, wall = _run([py, str(OT / script), str(src), str(work), 'r', repr(tol), str(L)], env, work, limit)
    if rc is None:
        return dict(native_status='timeout', solve_seconds=float(limit), limit_hit=True, call_wall_seconds=wall, solution=None, version=version)
    s = json.loads((work / 'r.solver.json').read_text())
    meta = dict(native_status=s.get('status'), solve_seconds=float(s['main_seconds']), limit_hit=s.get('status') == 'time_limit',
                child_returncode=rc, call_wall_seconds=wall, iterations=s.get('iterations'), version=version, solver=s,
                time_scope='worker timed window (model build, transfers, native solve, original-point return)',
                settings=dict(tolerance=tol, host_threads=1))
    meta['iterate_at_limit'] = meta['limit_hit']
    f = work / 'r.point.npz'
    if not f.exists():
        meta['solution'] = None; return meta
    with np.load(f) as z:
        if 'row' in z:      # grid indices (HOT)
            rows = np.fromfile(src / 'rows.bin', dtype=np.int64); cols = np.fromfile(src / 'cols.bin', dtype=np.int64)
            r = np.searchsorted(rows, z['row']); c = np.searchsorted(cols, z['col'])
            assert np.all(rows[r] == z['row']) and np.all(cols[c] == z['col'])
        else:               # support positions (HALO, HELLO)
            r = z['r']; c = z['c']
        P = np.zeros(data[2].shape); np.add.at(P, (r, c), z['value'])
        al = z['alpha'].copy(); be = z['beta'].copy()
    f.unlink()
    meta['solution'] = (P, -al, -be)
    return meta


STRUCT_METHODS.update(hot_gpu=('gpu', sparse_gpu), halo=('gpu', sparse_gpu), hello=('gpu', sparse_gpu))
