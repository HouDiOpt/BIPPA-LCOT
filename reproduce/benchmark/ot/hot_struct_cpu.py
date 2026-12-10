"""Run HOT on the CPU and recover the compact grid transport plan.

The reported time includes model construction, the solve and plan extraction.

Usage: python hot_struct_cpu.py BADMM_DIR OUT RUN_ID TOL L"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch

HOT_ROOT = Path(os.environ['BIPPA_HOT_ROOT'])
sys.path.insert(0, str(HOT_ROOT))
from full_gate import ProfileHOT, HOTSolver, AUTHOR_HASH  # noqa: E402
from structured import dual_squared, recover_sparse  # noqa: E402


def final_candidate(s, L, vals, inds, scale):
    if s.accepted is not None:
        result = dict(s.accepted)
        return result.pop('q'), result, 'converged'
    rows, cols = inds
    q = recover_sparse(s.x.detach().cpu().numpy(), float(s.b_scale), L, rows, cols, scale)
    dual = (s.y_bar * s.c_scale).detach().cpu().numpy()
    aa = dual[L*L:2*L*L][rows].copy(); bb = dual[2*L*L:][cols].copy()
    shift = bb[-1]; aa += shift; bb -= shift
    return q, dict(alpha=aa, beta=bb), 'iteration_limit'


def main(folder, out, run_id, tol, L):
    folder = Path(folder); out = Path(out); out.mkdir(parents=True, exist_ok=True); prefix = out / run_id
    tol = float(tol); L = int(L)
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    a = np.fromfile(folder / 'a.bin'); b = np.fromfile(folder / 'b.bin')
    rows = np.fromfile(folder / 'rows.bin', dtype=np.int64); cols = np.fromfile(folder / 'cols.bin', dtype=np.int64)
    warm = HOTSolver(b=np.r_[np.zeros(4), [.1, .2, .3, .4], [.4, .3, .2, .1]],
                     c=np.array([0, 1, 1, 0]*2+[0, 0, 1, 1, 1, 1, 0, 0], float), m=2, n=2, tolerance=1e-5, device='cpu', max_iters=100)
    warm.optimize(); del warm
    limit = float(os.environ.get('OT_LIMIT', '3600'))
    start = time.perf_counter()
    q = result = s = None; error = None; native_status = None; setup = None
    try:
        vals = [np.zeros(L*L), np.zeros(L*L)]; vals[0][rows] = a; vals[1][cols] = b; inds = (rows, cols)
        scale = float(max(((rows[i:i+64, None]//L-cols[None, :]//L)**2+(rows[i:i+64, None] % L-cols[None, :] % L)**2).max()
                          for i in range(0, len(rows), 64)))
        d = (np.arange(L)[:, None]-np.arange(L)[None, :])**2
        c = np.r_[np.tile(d.ravel(order='C'), L), np.repeat(d.ravel(order='F'), L)]/scale
        bb = np.concatenate([np.zeros(L*L), *vals])
        s = ProfileHOT(b=bb, c=c, m=L, n=L, tolerance=tol, device='cpu', max_iters=1_000_000_000)
        s.configure(L, vals, inds, scale)
        setup = time.perf_counter()-start
        s.optimize()
        q, result, native_status = final_candidate(s, L, vals, inds, scale)
    except Exception as exc:
        import traceback
        error = repr(exc) + '\n' + traceback.format_exc(); native_status = 'exception'
    end = time.perf_counter()
    if q is not None:
        np.savez(f'{prefix}.point.npz', row=q['row'], col=q['col'], value=q['value'], alpha=result['alpha'], beta=result['beta'])
    row = dict(method='HOT CPU', status=native_status, main_seconds=end-start, model_setup_seconds=setup, tol=tol,
               iterations=int(s.iter_count) if s is not None else None, source_sha256=AUTHOR_HASH, scale=scale if q is not None else None,
               internal={k: (result or {}).get(k) for k in ('eta_primal', 'eta_dual', 'eta_gap')}, max_iters=1_000_000_000,
               device='cpu', torch_threads=torch.get_num_threads(), error=error)
    Path(f'{prefix}.solver.json').write_text(json.dumps(row, indent=1, default=float))
    print(json.dumps({k: row[k] for k in ('status', 'main_seconds', 'iterations')}), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:6])
