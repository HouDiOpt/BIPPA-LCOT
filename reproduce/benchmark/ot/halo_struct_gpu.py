"""Run HALO with the grid API and the cuPDLPx backend.

The final refinement tolerance is 1e-8. Use the CUDA sm_86 build for the benchmark.

Usage: python halo_struct_gpu.py BADMM_DIR OUT RUN_ID TOL L"""
import inspect, json, os, sys, time, traceback
from pathlib import Path
import numpy as np
from scipy import sparse
from hierarchical_ot import GridConfig, emd2_grid
from hierarchical_ot.lp_solvers.cupdlpx import CuPDLPxSolver
import pycupdlpx
import cupy as cp


class Budget(Exception):
    pass


def main(folder, out, run_id, tol, L):
    folder = Path(folder); out = Path(out); out.mkdir(parents=True, exist_ok=True); prefix = out / run_id
    tol = float(tol); L = int(L); n = L*L; limit = float(os.environ.get('OT_LIMIT', '3600'))
    a = np.fromfile(folder / 'a.bin'); b = np.fromfile(folder / 'b.bin')
    rows = np.fromfile(folder / 'rows.bin', dtype=np.int64); cols = np.fromfile(folder / 'cols.bin', dtype=np.int64)
    warm = np.arange(1, 4097, dtype=float).reshape(64, 64); warm /= warm.sum()
    emd2_grid(warm, warm[::-1, ::-1].copy(), config=GridConfig(tolerance=1e-5, enable_profiling=False, printing={'enabled': False}),
              log=True, return_coupling=True, return_state=True)
    import gc; gc.collect(); cp.get_default_memory_pool().free_all_blocks(); cp.get_default_pinned_memory_pool().free_all_blocks()
    cp.cuda.Stream.null.synchronize()
    start = time.perf_counter(); deadline = start + limit
    row = dict(method='HALO', tol=tol, source_commit='1671ae690597deea1f17e3928d5ac282f8760d23', host_thread_budget=1,
               native_settings=dict(tolerance=tol, final_refinement_tolerance='author default 1e-8', other='official defaults'))
    original_class = pycupdlpx.cupdlpx; original_solve = CuPDLPxSolver.solve; current = {}; last = {}

    class NativeProxy:
        def __init__(self): self.native = original_class()
        def __getattr__(self, k): return getattr(self.native, k)
        def solve(self, params):
            remaining = deadline - time.perf_counter() - 30.
            if remaining <= 0: raise Budget('wall budget before LP; 30 seconds reserved for return')
            params = dict(params); params['time_sec_limit'] = remaining
            result = self.native.solve(params)
            if current.get('lp_form') == 'primal' and current['A_csc'].shape[0] == 2*n and result.get('x') is not None and result.get('y') is not None:
                A = current['A_csc']; assert np.all(np.diff(A.indptr) == 2)
                ij = A.indices.reshape(-1, 2); ri = ij.min(1); ci = ij.max(1) - n
                last.update(P=sparse.coo_matrix((np.array(result['x'], copy=True), (ri, ci)), shape=(n, n)).tocsr(),
                            dual=np.array(result['y'], copy=True), native_reason=result['termination_reason'])
            if time.perf_counter() >= deadline - 30. or 'TIME' in result.get('termination_reason', ''): raise Budget('native time budget reached')
            return result

    def observed(self, *args, **kwargs):
        bound = inspect.signature(original_solve).bind(self, *args, **kwargs); bound.apply_defaults(); current.clear(); current.update(bound.arguments)
        try: return original_solve(self, *args, **kwargs)
        finally: current.clear()
    pycupdlpx.cupdlpx = NativeProxy; CuPDLPxSolver.solve = observed
    try:
        vals = [np.zeros(n), np.zeros(n)]; vals[0][rows] = a; vals[1][cols] = b
        scale = float(max(((rows[i:i+64, None]//L-cols[None, :]//L)**2+(rows[i:i+64, None] % L-cols[None, :] % L)**2).max()
                          for i in range(0, len(rows), 64)))
        result = emd2_grid(vals[0].reshape(L, L), vals[1].reshape(L, L), config=GridConfig(tolerance=tol, enable_profiling=False, printing={'enabled': True}),
                           log=True, return_coupling=True, return_state=True)
        cp.cuda.Stream.null.synchronize()
        last.update(P=result['sparse_coupling'], dual=result['dual_source'], native_reason='api_return'); row['status'] = 'native_return'
    except Budget as exc: row.update(status='time_limit', error=str(exc))
    except Exception as exc: row.update(status='exception', error=repr(exc), traceback=traceback.format_exc())
    if last:
        P = last['P'].tocsr(); du = np.asarray(last['dual'], dtype=np.float64).ravel()*L*L/scale
        x = P[rows, :][:, cols].tocoo(); al = du[:n][rows]; be = du[n:][cols]
        row.update(native_reason=last['native_reason'], off_active_support_mass=float(P.sum()-x.data.sum()))
    cp.cuda.Stream.null.synchronize(); row['main_seconds'] = time.perf_counter() - start
    if last:
        np.savez(f'{prefix}.point.npz', r=x.row, c=x.col, value=x.data.astype(np.float64), alpha=al, beta=be)
    Path(f'{prefix}.solver.json').write_text(json.dumps(row, indent=1, default=float))
    print(json.dumps({k: row.get(k) for k in ('status', 'main_seconds', 'native_reason')}), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:6])
