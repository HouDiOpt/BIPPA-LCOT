"""One benchmark cell: load frozen input, build the method's model, solve with the
retry rule, evaluate every returned point on the original problem in FP64.

Protocol: Section 5 of the paper and reproduce/README.md.
Time = the solver's own solve time of the reported attempt; the
two attempts share one 3600 s budget and the sum is kept as solve_seconds_summed. Input reading, model construction, warm-up/JIT and
evaluation are excluded and recorded separately as wall times.
"""
import os, sys, time, json, hashlib, traceback
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

cfg = json.loads(Path(sys.argv[1]).read_text())
out = Path(cfg['output']); out.mkdir(parents=True, exist_ok=True)
BUDGET = float(cfg.get('budget_seconds', 3600.0))
r = dict(id=cfg['id'], config=cfg, status='starting', attempts=[], wall=dict(), affinity=sorted(os.sched_getaffinity(0)),
         cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), pid=os.getpid())
T0 = time.monotonic()


def atomic(p, v):
    p = Path(p); t = p.with_name(p.name + '.tmp'); t.write_text(json.dumps(v, indent=1, default=str)); os.replace(t, p)


def save():
    atomic(out / 'result.json', r)


def progress(phase, **kw):
    atomic(out / 'progress.json', dict(phase=phase, epoch=time.time(), **kw))


def classify(eta, tol):
    if not np.isfinite(eta):
        return 'failed_accuracy'
    return 'accurate' if eta <= tol else 'inaccurate' if eta <= 10 * tol else 'failed_accuracy'


def mem_text(text):
    """Out-of-memory evidence in a native message; NotRun('memory: ...') is the adapters' pre-launch memory guard."""
    t = text.lower()
    return any(s in t for s in ('out of memory', 'outofmemory', 'memory limit', '10001', 'bad_alloc',
                                'memory allocation failed', 'cudaerrormemoryallocation', 'notrun("memory:', "notrun('memory:"))


try:
    progress('load')
    root = Path(cfg['input'])
    files = {k: hashlib.sha256((root / k).read_bytes()).hexdigest() for k in ('arrays.npz', 'manifest.json')}
    digest = hashlib.sha256(''.join(f'{k} {v}\n' for k, v in sorted(files.items())).encode()).hexdigest()
    if digest != cfg['input_sha256']:
        raise RuntimeError(f'input identity mismatch {digest}')
    r['input_identity'] = dict(sha256=digest, files=files)
    from audit.interface import load_interface, assemble_full
    load, assemble, decode, evaluate = load_interface()
    pb = load(root)
    r['wall']['load_seconds'] = time.monotonic() - T0
    os.environ['LCOT_INSTANCE_WARMUP'] = '1' if cfg.get('instance_warmup') else '0'
    from adapters import LP_METHODS
    from special import SPECIAL_METHODS, dense_data, network_ready, plain_ot
    from struct_methods import STRUCT_METHODS
    method = cfg['method']
    progress('build')
    t = time.monotonic()
    if method in LP_METHODS:
        fn = LP_METHODS[method][1]
        d = assemble_full(pb, assemble, cfg.get('assembly_memory_limit', 64 * 1024**3))
        r.update(lp_shape=list(d['A'].shape), lp_nnz=int(d['A'].nnz))
        call = lambda tol, lim, tag: fn(d, method, tol, lim, out, tag)
        if method == 'hpr_cpu':
            from adapters import start_julia
            start_julia(out)
    elif method.startswith('ours_'):
        import ours
        r.update(lp_shape=[len(pb.a) + len(pb.b), len(pb.a) * len(pb.b)], package=str(ours.package(cfg)))
        call = lambda tol, lim, tag: ours.solve(cfg, tol, lim, out, tag)
    else:
        network_ready(pb)
        os.environ['LCOT_INPUT'] = str(root)        # OT adapters read the sibling input sidecar
        fn = (SPECIAL_METHODS | STRUCT_METHODS)[method][1]
        data = dense_data(pb)
        r.update(lp_shape=[len(pb.a) + len(pb.b), len(pb.a) * len(pb.b)])
        call = lambda tol, lim, tag: fn(pb, method, tol, lim, out, tag, data=data)
    r['wall']['build_seconds'] = time.monotonic() - t
    save()
    used = 0.0
    for k in range(2):
        tol = cfg['tol'] * 10.0 ** (-k)
        limit = BUDGET - used
        if limit <= 0:
            r['status'] = 'TL'; break
        progress('solve', attempt=k, used_before=used, solve_start_epoch=time.time())
        t = time.monotonic()
        meta = call(tol, limit, f'a{k}')
        a = dict(attempt=k, native_tolerance=tol, time_limit=limit, call_wall_seconds=time.monotonic() - t)
        vec = meta.pop('vectors', None); sol = meta.pop('solution', None); pt = meta.pop('point', None)
        a.update(native=meta); r['attempts'].append(a)
        used += float(meta['solve_seconds'])
        r['solve_seconds'] = float(meta['solve_seconds']); r['solve_seconds_summed'] = used
        progress('evaluate', attempt=k, used=used)
        save()
        tl = bool(meta.get('limit_hit') or used > BUDGET)
        if tl and vec is None and sol is None and pt is None:
            r['status'] = 'TL'; break
        if vec is None and sol is None and pt is None:
            # A native out-of-memory report without a solution (cuOpt error_status 6 "Memory allocation
            # failed") is ML, not E
            r['status'] = 'ML' if mem_text(json.dumps(meta, default=str)) else 'failed_no_solution'; break
        t = time.monotonic()
        if pt is not None:
            ev = ours.evaluate(pb, evaluate, pt)
        elif vec is not None:
            s = decode(pb, d, *vec)
            ev = evaluate(pb, s['p'], s['alpha'], s['beta'], s['w'], s.get('z'), s.get('lambdas'))
        else:
            P, alpha, beta = sol
            if plain_ot(pb):       # plain OT: no bounds, no bound duals
                ev = evaluate(pb, P, alpha, beta, [], np.zeros(0), np.zeros(0))
            else:
                raw = data[2] + alpha[:, None] + beta[None, :]
                z = np.maximum(-raw, 0.0); del raw
                ev = evaluate(pb, P, alpha, beta, [], z, np.zeros(0))
        a['evaluation'] = ev; a['evaluation_wall_seconds'] = time.monotonic() - t
        if pt is not None and cfg.get('delete_point'):     # Remove the temporary solution file
            try:
                Path(pt).unlink(); a['point_deleted'] = str(pt)
            except OSError as exc:
                a['point_delete_error'] = repr(exc)
        a['class'] = classify(ev['eta_max'], cfg['tol'])
        r['evaluation'] = ev; r['eta_max'] = ev['eta_max']
        save()
        if tl:          # iterate returned at the time limit (gurobi_pdhg): evaluated, the cell stays TL
            a['eta_at_limit'] = ev['eta_max']; r['status'] = 'TL'; save(); break
        if a['class'] in ('accurate', 'inaccurate') or k == 1:
            r['status'] = a['class']; break
except MemoryError as exc:
    r.update(status='ML', error=repr(exc))
except Exception as exc:
    text = repr(exc)
    mem = mem_text(text)
    r.update(status='ML' if mem else 'failed_error', error=text, traceback=traceback.format_exc())
finally:
    r['wall']['worker_total_seconds'] = time.monotonic() - T0
    progress('done')
    save()
    os._exit(0)
