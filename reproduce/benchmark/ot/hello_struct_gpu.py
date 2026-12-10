"""Run HELLO with squared Euclidean grid costs and a 100-iteration cap.

The requested tolerance sets both the LP and dual feasibility tolerances.

Usage: python hello_struct_gpu.py BADMM_DIR OUT RUN_ID TOL L"""
import json, os, sys, time, traceback
from dataclasses import replace
from pathlib import Path
import hello_ot
import numpy as np
import torch

TOL = float(sys.argv[4])
_original_internal_config = hello_ot.SolverOptions._to_internal_config
_effective = []


def _common_tol_config(self, **kwargs):
    config = _original_internal_config(self, **kwargs)
    config = replace(config, lp_tolerance=TOL, dual_feasibility_tolerance=TOL)
    _effective.append(dict(lp_tolerance=config.lp_tolerance, dual_feasibility_tolerance=config.dual_feasibility_tolerance,
                           cleaning_primal_tolerance=config.primal_tolerance, max_iterations=config.max_iterations))
    return config
hello_ot.SolverOptions._to_internal_config = _common_tol_config


def main(folder, out, run_id, L):
    folder = Path(folder); out = Path(out); out.mkdir(parents=True, exist_ok=True); prefix = out / run_id; L = int(L)
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    a = np.fromfile(folder / 'a.bin'); b = np.fromfile(folder / 'b.bin')
    row_ids = np.fromfile(folder / 'rows.bin', dtype=np.int64); col_ids = np.fromfile(folder / 'cols.bin', dtype=np.int64)
    warm_opts = hello_ot.SolverOptions(backend='native', torch_device='cuda', verbose='off')
    warm = hello_ot.solve(np.array([[0.], [1.]], dtype=np.float32), np.array([[0.], [1.]], dtype=np.float32),
                          source_mass=np.array([.4, .6]), target_mass=np.array([.5, .5]), cost='l2^2', options=warm_opts)
    assert warm.metadata.get('backend') == 'native'
    del warm, warm_opts
    import gc; gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    start = time.perf_counter(); rows = None
    row = dict(method='HELLO-native', tol=TOL, source_commit='25eb7d7c4fa214450342ac02e5ce8b2416e15d1c', host_thread_budget=1,
               torch_version=torch.__version__, torch_cuda=torch.version.cuda)
    try:
        scale_squared = float(max(((row_ids[i:i+64, None]//L-col_ids[None, :]//L)**2+(row_ids[i:i+64, None] % L-col_ids[None, :] % L)**2).max()
                                  for i in range(0, len(row_ids), 64)))
        scale = np.sqrt(scale_squared)
        source = np.stack(np.divmod(row_ids, L), axis=1).astype(np.float32)/scale
        target = np.stack(np.divmod(col_ids, L), axis=1).astype(np.float32)/scale
        opts = hello_ot.SolverOptions(backend='native', torch_device='cuda', verbose='off')
        result = hello_ot.solve(source, target, source_mass=a, target_mass=b, cost='l2^2', options=opts, max_iterations=100)
        torch.cuda.synchronize()
        if result.metadata.get('backend') != 'native':
            raise RuntimeError(f'HELLO returned backend {result.metadata.get("backend")}')
        sol = result.solution
        rows = np.asarray(sol.rows, dtype=np.int64); cols = np.asarray(sol.cols, dtype=np.int64)
        values = np.asarray(sol.values, dtype=np.float64)
        alpha = np.asarray(sol.source_dual, dtype=np.float64); beta = np.asarray(sol.target_dual, dtype=np.float64)
        torch.cuda.synchronize()
        row.update(status='RETURNED', effective_configs=_effective[-3:], solution_nnz=int(values.size), cost_scale=scale_squared,
                   native_total_wall_time=float(result.total_wall_time), native_reported_objective=float(result.objective),
                   native_metadata={str(k): str(v) for k, v in dict(result.metadata).items()})
    except Exception as exc:
        row.update(status='exception', error=repr(exc), traceback=traceback.format_exc())
    torch.cuda.synchronize(); row['main_seconds'] = time.perf_counter() - start
    if rows is not None:
        np.savez(f'{prefix}.point.npz', r=rows, c=cols, value=values, alpha=alpha, beta=beta)
    Path(f'{prefix}.solver.json').write_text(json.dumps(row, indent=1, default=float))
    print(json.dumps({k: row.get(k) for k in ('status', 'main_seconds', 'solution_nnz')}), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[5])
