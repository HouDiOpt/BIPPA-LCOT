"""BIPPA benchmark adapter and independent evaluation of saved plans."""
import json, subprocess, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def package(cfg):
    return Path(cfg['package'])


def solve_formal(cfg, tol, limit, out, tag):
    """Run the BIPPA driver and return its timed result."""
    device = 'gpu' if cfg['platform'] == 'gpu' else 'cpu'
    d = Path(out) / f'ours_{tag}'; d.mkdir(parents=True, exist_ok=True)
    with (d / 'child.log').open('w') as f:
        rc = subprocess.run([sys.executable, str(HERE.parent / 'drivers' / 'ours_formal_run.py'), cfg['mode'], cfg['driver'], cfg['package'],
                             cfg['input'], device, repr(tol), repr(float(limit)), str(d)] + ([cfg['engine']] if cfg.get('engine') else []) + (['--driver-args'] + list(cfg['driver_args']) if cfg.get('driver_args') else []),
                            stdout=f, stderr=subprocess.STDOUT).returncode
    try:
        meta = json.loads((d / 'meta.json').read_text())
    except (OSError, ValueError):
        tail = (d / 'child.log').read_text(errors='replace')[-2000:]
        oom = any(s in tail for s in ('CUDA error 2 ', 'cudaErrorMemoryAllocation', 'out of memory', 'OutOfMemory'))
        raise (MemoryError if oom else RuntimeError)(f'ours child exited rc={rc} without result: {tail[-600:]}')
    if 'error' in meta:
        oom = any(s in meta['error'] for s in ('OutOfMemory', 'out of memory', 'cudaErrorMemoryAllocation'))
        raise (MemoryError if oom else RuntimeError)(f"ours child error: {meta['error']}")
    res = meta['result']; charged = float(meta['charged_seconds'])
    r = dict(native_status='certified' if res.get('certified') else 'not_certified', solve_seconds=charged,
             limit_hit=(not res.get('certified')) and charged >= 0.99 * float(limit), child_returncode=rc,
             driver_total_seconds=res.get('total_seconds'), make_seconds_added=sum(meta.get('make_seconds') or []),
             driver_wall_seconds=meta.get('driver_wall_seconds'), point_write_seconds=meta.get('point_write_seconds'),
             package=cfg['package'], driver=cfg['driver'], mode=cfg['mode'], device=device, engine_file=meta.get('engine_file'),
             package_internal=res.get('internal'), package_audit=res.get('audit'),
             settings=dict(tol=tol, cap=float(limit), threads=1, driver_defaults=True),
             version=cfg.get('package_label', '1.0.0'))
    if cfg['mode'] == 'run':      # total including initialization; setup listed separately
        r.update(inner_driver=meta.get('inner_driver'), inner_mode=meta.get('inner_mode'), setup_seconds=meta.get('setup_seconds'),
                 pre_driver_seconds=meta.get('pre_driver_seconds'), post_clock_excluded_seconds=meta.get('post_clock_excluded_seconds'),
                 wall_from_process_start=meta.get('wall_from_process_start'), input_load_seconds=meta.get('input_load_seconds'),
                 charged_rule='total including initialization')
    r['point'] = meta.get('point'); r['loaded'] = meta.get('loaded')
    return r


def solve(cfg, tol, limit, out, tag):
    return solve_formal(cfg, tol, limit, out, tag)


class _Rows:
    """Row-block access p[s:e] for the evaluator (dense, sparse or packed plans)."""
    def __init__(self, z, pb):
        self.z, self.pb = z, pb; self.kind = str(z['kind'])
        if self.kind == 'csr':
            from scipy import sparse
            self.P = sparse.csr_matrix((z['data'], z['indices'], z['indptr']), shape=tuple(z['shape']))
        elif self.kind == 'dense':
            self.P = z['P']
        else:
            self.bits, self.keys, self.values = z['bits'], z['keys'], z['values']; self.cap = float(z['capacity'])

    def __getitem__(self, sl):
        s, e = sl.start, sl.stop
        if self.kind == 'csr':
            return self.P[s:e].toarray()
        if self.kind == 'dense':
            return np.asarray(self.P[s:e], dtype=np.float64)
        a, b = np.asarray(self.pb.a), np.asarray(self.pb.b); n = len(b)
        mask = np.unpackbits(self.bits[s:e], axis=1, count=n, bitorder='little')
        P = self.cap * a[s:e, None] * b * mask
        take = (self.keys >= s * n) & (self.keys < e * n); P.ravel()[self.keys[take] - s * n] = self.values[take]
        return P


class _Theta:
    """Theta = max(-S, 0) by row blocks, S = C + alpha + beta + side adjoints (benchmark convention)."""
    def __init__(self, pb, alpha, beta, w):
        self.pb, self.alpha, self.beta, self.w = pb, alpha, beta, w

    def __getitem__(self, sl):
        s, e = sl.start, sl.stop; pb = self.pb; n = pb.shape[1]
        raw = pb.cost.block(s, e) + self.alpha[s:e, None] + self.beta[None, :]
        for r, v in zip(pb.rows, self.w):
            raw = raw + r.adjoint_block(v, s, e, n)
        return np.maximum(-raw, 0.0)


def evaluate(pb, evaluate_fn, path):
    """Frozen evaluator on the benchmark's own loaded problem (bounded: block access; unbounded S3/S4: the
    explicit evaluator on the full returned plan, no capacity duals)."""
    z = np.load(path)
    alpha = np.asarray(z['alpha'], dtype=np.float64); beta = np.asarray(z['beta'], dtype=np.float64)
    w = [np.asarray(z[f'w{i}'], dtype=np.float64) for i in range(len(pb.rows))]
    if not pb.cap_product:
        kind = str(z['kind'])
        if kind == 'csr':
            from scipy import sparse
            P = sparse.csr_matrix((z['data'], z['indices'], z['indptr']), shape=tuple(z['shape']))
        elif kind == 'dense':
            P = np.asarray(z['P'], dtype=np.float64)
        else:
            raise ValueError(f'packed plan returned for an unbounded problem')
        lam = np.asarray(z['lambdas'], dtype=np.float64) if 'lambdas' in z.files else np.zeros(len(pb.rows))
        return evaluate_fn(pb, P, alpha, beta, w, None, lam)
    return evaluate_fn(pb, _Rows(z, pb), alpha, beta, w, _Theta(pb, alpha, beta, w), np.zeros(0))
