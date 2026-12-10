"""Single-threaded Python 3.10 adapter for POT and OR-Tools.

  ot_py310.py pot  WORK   a.npy b.npy C.npy -> P.npy u.npy v.npy result.json   (ot.emd)
  ot_py310.py pdlp WORK   lp.npz (A csr, c, rhs, eq, ub, tol, limit) -> x.npy y.npy rc.npy result.json
                          (OR-Tools PDLP, num_threads 1, eps_optimal_absolute = eps_optimal_relative = tol,
                           iteration_limit 2^31-1, time_sec_limit = the remaining budget)
"""
import json, sys, time
from pathlib import Path
import numpy as np

mode, work = sys.argv[1], Path(sys.argv[2])
if mode == 'pot':
    import ot
    a, b, C = (np.load(work / f'{k}.npy') for k in ('a', 'b', 'C'))
    t = time.perf_counter()
    G, log = ot.emd(a, b, C, numItermax=int(1e9), log=True, numThreads=1)
    sec = time.perf_counter() - t
    np.save(work / 'P.npy', G); np.save(work / 'u.npy', log['u']); np.save(work / 'v.npy', log['v'])
    (work / 'result.json').write_text(json.dumps(dict(seconds=sec, result_code=int(log['result_code']), warning=log.get('warning'),
                                                      cost=float(log['cost']), version=ot.__version__)))
elif mode == 'pdlp':
    from scipy import sparse
    from ortools.pdlp import solvers_pb2, solve_log_pb2
    from ortools.pdlp.python import pdlp
    import ortools
    z = np.load(work / 'lp.npz')
    A = sparse.csr_matrix((z['data'], z['indices'], z['indptr']), shape=tuple(z['shape']))
    eq = z['eq'].astype(bool); rhs = z['rhs']; tol = float(z['tol']); limit = float(z['limit'])
    qp = pdlp.QuadraticProgram()
    qp.objective_vector = z['c']
    qp.constraint_lower_bounds = np.where(eq, rhs, -np.inf)
    qp.constraint_upper_bounds = rhs
    qp.variable_lower_bounds = np.zeros(z['c'].size)
    qp.variable_upper_bounds = z['ub']
    qp.constraint_matrix = A
    p = solvers_pb2.PrimalDualHybridGradientParams(); p.num_threads = 1
    p.termination_criteria.iteration_limit = 2_147_483_647
    crit = p.termination_criteria.simple_optimality_criteria
    crit.eps_optimal_absolute = tol; crit.eps_optimal_relative = tol
    p.termination_criteria.time_sec_limit = limit
    t = time.perf_counter(); r = pdlp.primal_dual_hybrid_gradient(qp, p); wall = time.perf_counter() - t
    np.save(work / 'x.npy', np.asarray(r.primal_solution)); np.save(work / 'y.npy', np.asarray(r.dual_solution))
    np.save(work / 'rc.npy', np.asarray(r.reduced_costs))
    (work / 'result.json').write_text(json.dumps(dict(
        status=solve_log_pb2.TerminationReason.Name(r.solve_log.termination_reason), iterations=int(r.solve_log.iteration_count),
        seconds=float(r.solve_log.solve_time_sec), wall=wall, version=ortools.__version__,
        settings=dict(num_threads=1, eps_optimal_absolute=tol, eps_optimal_relative=tol, iteration_limit=2_147_483_647,
                      time_sec_limit=limit))))
else:
    raise SystemExit(f'unknown mode {mode}')
