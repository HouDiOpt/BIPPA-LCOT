"""Plain-OT comparators (class A) in the benchmark protocol of the paper.

Each adapter receives the dense data (a, b, C) of a plain-OT instance (no bounds, no side rows) and returns the
adapters.py metadata dict with 'solution' = (P, alpha, beta) in the evaluator convention raw = C + alpha + beta,
i.e. alpha = -f, beta = -g for OT potentials with f_i + g_j <= C_ij. Each solver uses its own stopping
test at the requested tolerance and one CPU thread.
  badmm_ot_cpu / badmm_ot_gpu  General-cost BADMM (hou2026otbadmm).
                               The penalty starts at 0.1 and stays fixed in tier H. The relaxation is 1.5,
                               X0 = ab^T, and checks are at iteration 1 and every 5. GPU exponentials use
                               FP32 (BADMM_MIXED=1). The compact point represents
                               P = exp(la_i + lb_j - tau C_ij) with the paper's duals (alpha, beta).
  pot_emd                      POT ot.emd(a, b, C, numItermax=1e9, log=True, numThreads=1), POT 0.9.5.
The charged time is the solver's own timed window: BADMM main_seconds (including cost construction on CPU),
POT the wall time of ot.emd.
"""
import sys, json, os, subprocess, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OT = HERE / 'ot'
BADMM_REFERENCE = OT / 'badmm_reference'
OT_PY = os.environ.get('BIPPA_PYTHON_OT', sys.executable)
JULIA = os.environ.get('BIPPA_OT_JULIA', 'julia')   # the harness's Julia 1.13.1 binary (read only)


def badmm_env(env, *, gpu, accel=False):
    roots = [('OT_GPU_FORMAL', 'BIPPA_BADMM_GPU_ROOT', BADMM_REFERENCE / 'gpu')] if gpu else [
        ('OT_FROZEN_CPU', 'BIPPA_BADMM_CPU_ROOT', BADMM_REFERENCE / 'cpu' / 'guarded'),
    ]
    if accel:
        roots.append(('OT_ACCEL_DIR', 'BIPPA_BADMM_CPU_ACCEL', BADMM_REFERENCE / 'cpu_accel'))
    for worker_var, adapter_var, default in roots:
        env[worker_var] = env.get(adapter_var, env.get(worker_var, str(default)))


def _badmm_dir():
    return Path(os.environ['LCOT_INPUT']).parent / 'badmm'


def badmm(pb, method, tol, limit, out, tag, data=None):
    src = _badmm_dir(); work = out / f'badmm_{tag}'; work.mkdir(parents=True, exist_ok=True)
    L = json.loads((src / 'manifest.json').read_text())['L']
    gpu = method == 'badmm_ot_gpu'
    policy = 'fixed' if tol <= 1e-8 else 'adaptive'
    env = dict(os.environ, JULIA_NUM_THREADS='1', BADMM_POLICY=policy)
    badmm_env(env, gpu=gpu, accel=not gpu)
    if gpu:
        env['BADMM_MIXED'] = '1'
        env.pop('LD_LIBRARY_PATH', None)          # CUDA.jl uses its own artifacts
    dev = 'gpu' if gpu else 'cpu'
    cmd = [JULIA, '--startup-file=no', '--threads=1', f'--project={OT / ("env_" + dev)}', str(OT / ('worker_gpu_a11.jl' if gpu and os.environ.get('LCOT_INSTANCE_WARMUP') == '1' else f'worker_{dev}.jl')),
           str(src), str(work), 'r', repr(tol), str(L)]
    t = time.monotonic()
    try:
        with (work / 'log.txt').open('w') as f:
            rc = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=limit + 60).returncode
    except subprocess.TimeoutExpired:
        return dict(native_status='timeout', solve_seconds=float(limit), limit_hit=True, call_wall_seconds=time.monotonic() - t,
                    solution=None, settings=dict(policy=policy), version='BADMM (general cost)' + (' GPU' if gpu else ''))
    s = json.loads((work / 'r.solver.json').read_text())
    status = s.get('native_status', s.get('status'))
    meta = dict(native_status=status, solve_seconds=float(s['main_seconds']), limit_hit=False, child_returncode=rc,
                call_wall_seconds=time.monotonic() - t, iterations=s.get('native_iterations', s.get('iterations')),
                version=s['method'], solver=s, time_scope='worker main_seconds (CPU includes cost construction)',
                settings=dict(tol=tol, policy=policy, rho0=0.1, relaxation=1.5, start='ab^T, Z0=0', check='iteration 1 and every 5',
                              exponentials='FP32 (BADMM_MIXED=1)' if gpu else 'FP64 MKL VML, mask below -746', threads=1))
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


def pot_emd(pb, method, tol, limit, out, tag, data=None):
    work = out / f'pot_{tag}'; work.mkdir(parents=True, exist_ok=True)
    a, b, C, _ = data
    for k, v in (('a', a), ('b', b), ('C', C)):
        np.save(work / f'{k}.npy', v)
    t = time.monotonic()
    try:
        with (work / 'log.txt').open('w') as f:
            rc = subprocess.run([OT_PY, '-I', str(OT / 'ot_py310.py'), 'pot', str(work)], stdout=f, stderr=subprocess.STDOUT,
                                timeout=limit + 60).returncode
    except subprocess.TimeoutExpired:
        return dict(native_status='timeout', solve_seconds=float(limit), limit_hit=True, solution=None, version='POT')
    finally:
        (work / 'C.npy').unlink(missing_ok=True)
    s = json.loads((work / 'result.json').read_text())
    meta = dict(native_status=s['result_code'], solve_seconds=float(s['seconds']), limit_hit=False, child_returncode=rc,
                call_wall_seconds=time.monotonic() - t, version='POT ' + s['version'], warning=s.get('warning'),
                time_scope='wall time of ot.emd', settings=dict(numItermax=int(1e9), numThreads=1, log=True))
    P = np.load(work / 'P.npy'); u = np.load(work / 'u.npy'); v = np.load(work / 'v.npy')
    for k in ('P', 'u', 'v', 'a', 'b'):
        (work / f'{k}.npy').unlink()
    meta['solution'] = (P, -u, -v)
    return meta


def sqsn(pb, method, tol, limit, out, tag, data=None):
    """SqSN: x = vec(P) column-major, y = (f, g) with m+n-1 or m+n entries (the omitted target
    potential is fixed to 0, as in the BADMM paper (hou2026otbadmm))."""
    work = out / f'sqsn_{tag}'; work.mkdir(parents=True, exist_ok=True)
    a, b, C, _ = data; m, n = C.shape
    a.tofile(work / 'a.bin'); b.tofile(work / 'b.bin'); np.asfortranarray(C).ravel(order='F').tofile(work / 'C.bin')
    env = dict(os.environ, JULIA_NUM_THREADS='1')
    t = time.monotonic()
    try:
        with (work / 'log.txt').open('w') as f:
            rc = subprocess.run([JULIA, '--startup-file=no', '--threads=1', f'--project={OT / "env_cpu"}', str(OT / 'sqsn_run.jl'),
                                 str(work), repr(tol)], env=env, stdout=f, stderr=subprocess.STDOUT, timeout=limit + 60).returncode
    except subprocess.TimeoutExpired:
        return dict(native_status='timeout', solve_seconds=float(limit), limit_hit=True, solution=None, version='SqSN')
    finally:
        (work / 'C.bin').unlink(missing_ok=True)
    s = json.loads((work / 'result.json').read_text())
    meta = dict(native_status='returned', solve_seconds=float(s['seconds']), limit_hit=False, child_returncode=rc,
                call_wall_seconds=time.monotonic() - t, version='SqSN author ' + s['source_sha256'][:12], solver=s,
                time_scope='wall time of SmoothingNewton', settings=dict(const_r=.75, expon=1.25, stop_tol=tol, max_iter=1000000,
                                                                          line_search_cutoff=1e-8, blas='MKL 1 thread'))
    x = np.fromfile(work / 'x.bin'); y = np.fromfile(work / 'y.bin')
    for k in ('x', 'y', 'a', 'b'):
        (work / f'{k}.bin').unlink()
    if y.size == m + n - 1:
        y = np.r_[y, 0.0]
    meta['solution'] = (x.reshape((m, n), order='F'), -y[:m], -y[m:])
    return meta


def pdot(pb, method, tol, limit, out, tag, data=None):
    """PDOT (author commit 7e1d762): dense FP64 P and the paper's duals; the iterate at the time
    limit is kept (evaluated, cell TL)."""
    work = out / f'pdot_{tag}'; work.mkdir(parents=True, exist_ok=True)
    a, b, C, _ = data; m, n = C.shape
    a.tofile(work / 'a.bin'); b.tofile(work / 'b.bin'); C.ravel(order='F').tofile(work / 'C.bin')
    env = dict(os.environ, JULIA_NUM_THREADS='1')
    env.pop('LD_LIBRARY_PATH', None)              # CUDA.jl uses its own artifacts
    t = time.monotonic()
    try:
        with (work / 'log.txt').open('w') as f:
            rc = subprocess.run([JULIA, '--startup-file=no', '--threads=1', f'--project={OT / "env_gpu"}', str(OT / ('pdot_run_a11.jl' if os.environ.get('LCOT_INSTANCE_WARMUP') == '1' else 'pdot_run.jl')),
                                 str(work), repr(tol), repr(float(limit))], env=env, stdout=f, stderr=subprocess.STDOUT,
                                timeout=limit + 120).returncode
    except subprocess.TimeoutExpired:
        return dict(native_status='timeout', solve_seconds=float(limit), limit_hit=True, solution=None, version='PDOT 7e1d762')
    finally:
        (work / 'C.bin').unlink(missing_ok=True)
    s = json.loads((work / 'result.json').read_text())
    meta = dict(native_status=s['status'], solve_seconds=float(s['seconds']), limit_hit='TIME' in s['status'].upper(),
                child_returncode=rc, call_wall_seconds=time.monotonic() - t, iterations=s['iterations'],
                version='PDOT ' + s['source_commit'][:7], solver=s, time_scope='model build + PDOT.optimize (after warm-up)',
                settings=dict(norm='L2', eps_optimal_absolute=tol, eps_optimal_relative=tol, restart='ADAPTIVE_KKT KKT_GREEDY 1000 .36 .1 .9 .5',
                              pdhg='PdhgParameters(1., false, 2, true, 128)', step='AdaptiveStepsizeParams(2, 1)',
                              iteration_limit='typemax(Int32)', time_sec_limit=float(limit) - 5))
    meta['iterate_at_limit'] = meta['limit_hit']
    P = np.fromfile(work / 'P.bin').reshape((m, n), order='F'); al = np.fromfile(work / 'alpha.bin'); be = np.fromfile(work / 'beta.bin')
    for k in ('P', 'alpha', 'beta', 'a', 'b'):
        (work / f'{k}.bin').unlink()
    meta['solution'] = (P, -al, -be)
    return meta


OT_METHODS = dict(badmm_ot_cpu=('cpu', badmm), badmm_ot_gpu=('gpu', badmm), pot_emd=('cpu', pot_emd), sqsn=('cpu', sqsn),
                  pdot=('gpu', pdot))
