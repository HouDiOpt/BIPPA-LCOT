"""Run HOT on the GPU and recover the compact plan in COO format.

The reported time includes cost and model construction, transfers, the solve
and plan extraction. The solve leaves 30 seconds for extraction.

Usage: python hot_struct_gpu.py BADMM_DIR OUT RUN_ID TOL L"""
import hashlib, importlib.util, json, os, sys, time, traceback
from pathlib import Path
import numpy as np
import torch

AUTHOR = Path(os.environ['BIPPA_HOT_AUTHOR'])
SHA = 'b477730b66a488364fdc8f35c969f7c6e11991e0a31f7d90300c7889fbda8d79'
assert hashlib.sha256(AUTHOR.read_bytes()).hexdigest() == SHA
spec = importlib.util.spec_from_file_location('author_hot', AUTHOR); module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
HOT = module.HOTSolver
sys.path.insert(0, os.environ['BIPPA_HOT_ROOT'])
from structured import recover_sparse  # noqa: E402


class Limit(Exception):
    pass


def main(folder, out, run_id, tol, L):
    folder = Path(folder); out = Path(out); out.mkdir(parents=True, exist_ok=True); prefix = out / run_id
    tol = float(tol); L = int(L); limit = float(os.environ.get('OT_LIMIT', '3600'))
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.cuda.set_device(0)
    a = np.fromfile(folder / 'a.bin'); b = np.fromfile(folder / 'b.bin')
    rows = np.fromfile(folder / 'rows.bin', dtype=np.int64); cols = np.fromfile(folder / 'cols.bin', dtype=np.int64)
    warm = HOT(b=np.r_[np.zeros(4), [.1, .2, .3, .4], [.4, .3, .2, .1]], c=np.array([0, 1, 1, 0]*2+[0, 0, 1, 1, 1, 1, 0, 0], float),
               m=2, n=2, tolerance=1e-5, device='cuda', max_iters=100)
    warm.optimize(); del warm
    import gc; gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    start = time.perf_counter(); deadline = start + limit
    row = dict(method='HOT GPU', tol=tol, source_sha256=SHA, torch_threads=1, max_iters=1_000_000_000)
    q = du = None; status = 'native_return'
    try:
        scale = float(max(((rows[i:i+64, None]//L-cols[None, :]//L)**2+(rows[i:i+64, None] % L-cols[None, :] % L)**2).max()
                          for i in range(0, len(rows), 64)))
        vals = [np.zeros(L*L), np.zeros(L*L)]; vals[0][rows] = a; vals[1][cols] = b
        d = (np.arange(L)[:, None]-np.arange(L)[None, :])**2
        c = np.r_[np.tile(d.ravel(order='C'), L), np.repeat(d.ravel(order='F'), L)]/scale
        rhs = np.concatenate([np.zeros(L*L), *vals])
        original_update = HOT.update

        def bounded(self):
            original_update(self)
            if time.perf_counter() >= deadline - 30.:
                raise Limit('main wall budget reserves 30 seconds for return')
        HOT.update = bounded
        s = HOT(rhs, c, L, L, tolerance=tol, device='cuda', max_iters=1_000_000_000)
        del c, rhs, d
        row['model_setup_seconds'] = time.perf_counter() - start
        try:
            s.optimize()
        except Limit as exc:
            status = 'time_limit'; row['error'] = str(exc)
        torch.cuda.synchronize()
        x = s.x.detach().cpu().numpy()
        du = s.y_bar.detach().cpu().numpy(); du *= float(s.c_scale); du *= float(s.c_Max)
        q = recover_sparse(x, float(s.b_scale), L, rows, cols, scale)
        row.update(status=status, iterations=int(s.iter_count), cost_scale=scale, c_Max=float(s.c_Max), kkt=float(s.kkt_res))
    except Exception as exc:
        row.update(status='OOM' if isinstance(exc, torch.cuda.OutOfMemoryError) else 'exception', error=repr(exc), traceback=traceback.format_exc())
    torch.cuda.synchronize(); row['main_seconds'] = time.perf_counter() - start
    if q is not None:
        np.savez(f'{prefix}.point.npz', row=q['row'], col=q['col'], value=q['value'], alpha=du[L*L:2*L*L][rows], beta=du[2*L*L:][cols])
    Path(f'{prefix}.solver.json').write_text(json.dumps(row, indent=1, default=float))
    print(json.dumps({k: row.get(k) for k in ('status', 'main_seconds', 'iterations')}), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:6])
