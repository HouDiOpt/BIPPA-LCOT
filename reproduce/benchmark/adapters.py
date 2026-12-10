"""Comparator adapters for the LCOT benchmark.

Every adapter receives the original full LP d = (A, c, ub, rhs, eq) with lb = 0,
a stopping tolerance, a native time limit (remaining solve budget) and an output
folder. It returns a dict with
  vectors        (x, pi, rc) in the convention of the frozen decoder, or None,
  solve_seconds  the solver's own solve time (presolve included, model
                 construction excluded),
  limit_hit      True if the solver stopped at its time limit,
  native_status, settings, version and other metadata.
Settings: stopping tolerance = tier tolerance; one thread; all other parameters
(presolve, crossover, scaling, method-internal choices) at the solver default.
the keys gurobi_bar_nox, cplex_bar_nox and mosek_ipm_nox are the
same interior-point runs with crossover switched off (interior solution returned).
hprc reports HPR timing.total_time (presolve + setup + scaling +
solve; bridge liblcot_hpr_bridge_total.so), cupdlpx the wall time of model.optimize()
(presolve + setup + scaling + solve + postsolve); the solve-phase-only values are kept as
hprc_solve_only / cupdlpx_runtime_only.
"""
import os, sys, time, json, ctypes as ct, subprocess
from pathlib import Path
import numpy as np


BRIDGE = Path(os.environ.get('BIPPA_HPRC_BRIDGE', Path(__file__).with_name('liblcot_hpr_bridge_total.so')))   # exports timing.total_time
JULIA = os.environ.get('BIPPA_HPR_JULIA', 'julia')
HPR_PROJECT = os.environ.get('BIPPA_HPR_PROJECT', '')


def _clean(v):
    a = np.asarray(v, dtype=np.float64)
    if not np.isfinite(a).all():
        raise FloatingPointError('non-finite returned vector')
    return a


def _rows(d):
    eq = np.asarray(d['eq'], dtype=bool)
    lower = np.where(eq, d['rhs'], -np.inf).astype(np.float64)
    upper = np.ascontiguousarray(d['rhs'], dtype=np.float64)
    return eq, lower, upper


# ----------------------------------------------------------------- Gurobi
MODEL_TO_SOLUTION = 'model_to_solution'


def _charged(meta, t0):
    """charged time = wall from model construction to the extracted solution."""
    meta['solver_reported_seconds'] = meta['solve_seconds']; meta['solve_seconds'] = time.monotonic() - t0
    meta['time_scope_rule'] = MODEL_TO_SOLUTION; return meta


PDHG = ('gurobi_pdhg', 'gurobi_pdhg_gpu', 'gurobi_pdhg_nox', 'gurobi_pdhg_gpu_nox')


def gurobi(d, method, tol, limit, out, tag):
    import gurobipy as gp
    env = gp.Env(empty=True)
    env.setParam('OutputFlag', 1)
    env.setParam('LogToConsole', 0)
    env.setParam('LogFile', str(out / f'native_{tag}.log'))
    env.start()
    t0 = time.monotonic()            # after the licence/environment start; model build, solve and extraction
    m = gp.Model(env=env)
    try:
        eq, _, _ = _rows(d)
        x = m.addMVar(len(d['c']), lb=0.0, ub=d['ub'], obj=d['c'])
        m.addMConstr(d['A'], x, np.where(eq, '=', '<'), d['rhs'])
        m.update()
        p = dict(Threads=1, TimeLimit=max(1e-3, limit - (time.monotonic() - t0)), FeasibilityTol=tol, OptimalityTol=tol)
        if method == 'gurobi_ds':
            p.update(Method=1)
        elif method in ('gurobi_bar', 'gurobi_bar_nox'):
            p.update(Method=2, BarConvTol=tol)
            if method == 'gurobi_bar_nox':
                p.update(Crossover=0)
        elif method in PDHG:
            p.update(Method=6, PDHGGPU=1 if method.startswith('gurobi_pdhg_gpu') else 0,
                     PDHGConvTol=tol, PDHGRelTol=tol, PDHGAbsTol=tol)
            if method.endswith('_nox'):
                p.update(Crossover=0)        # tier M without crossover, as the IPMs
        else:
            raise ValueError(method)
        for k, v in p.items():
            m.setParam(k, v)
        m.optimize()
        st = int(m.Status)
        meta = dict(native_status=st, solve_seconds=float(m.Runtime),
                    limit_hit=st == gp.GRB.TIME_LIMIT,
                    version='.'.join(map(str, gp.gurobi.version())),
                    settings={k: m.getParamInfo(k)[2] for k in p},
                    defaults_readback=dict(Presolve=m.Params.Presolve, Crossover=m.Params.Crossover),
                    iterations=float(m.IterCount), barrier_iterations=int(m.BarIterCount))
        if st in (gp.GRB.MEM_LIMIT,):
            raise MemoryError('Gurobi memory limit')
        if method in PDHG and meta['limit_hit']:
            # Crossover=0 lets Gurobi expose the last PDHG iterate at the time limit even when SolCount is 0.
            try:
                meta['vectors'] = (_clean(m.X), _clean(m.Pi), _clean(m.RC)); meta['iterate_at_limit'] = True
            except gp.GurobiError as exc:
                meta['vectors'] = None; meta['iterate_at_limit'] = False; meta['iterate_error'] = repr(exc)
            return _charged(meta, t0)
        if not m.SolCount or meta['limit_hit']:
            meta['vectors'] = None
            return _charged(meta, t0)
        # gurobi_pdhg(_gpu) at TimeLimit : keep Gurobi's current iterate; the worker evaluates it and the
        # cell stays TL with the eta_max of that iterate
        meta['iterate_at_limit'] = False
        meta['vectors'] = (_clean(m.X), _clean(m.Pi), _clean(m.RC))
        return _charged(meta, t0)
    finally:
        m.dispose()
        env.dispose()


# ------------------------------------------------------------------ CPLEX
_CPX = os.environ.get('BIPPA_CPLEX_LIBRARY', 'libcplex2220.so')
CPX_PARAM = dict(THREADS=1067, TILIM=1039, EPRHS=1016, EPOPT=1014, BAREPCOMP=3002, LPMETHOD=1062,
                 NETEPRHS=5003, NETEPOPT=5002, SCRIND=1035, SOLUTIONTYPE=1147)


def cplex_lp(A_csc, c, lb, ub, rhs, sense, method, tol, limit, out, tag):
    """CPLEX callable library (large API) so that the full LP is copied from arrays."""
    lib = ct.CDLL(str(_CPX))
    P, I, D, L = ct.c_void_p, ct.c_int, ct.c_double, ct.c_longlong
    dp = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    ip = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
    lp64 = np.ctypeslib.ndpointer(dtype=np.int64, flags='C_CONTIGUOUS')
    lib.CPXLopenCPLEX.restype = P; lib.CPXLopenCPLEX.argtypes = [ct.POINTER(I)]
    lib.CPXLcreateprob.restype = P; lib.CPXLcreateprob.argtypes = [P, ct.POINTER(I), ct.c_char_p]
    lib.CPXLcopylp.argtypes = [P, P, I, I, I, dp, dp, ct.c_char_p, lp64, ip, ip, dp, dp, dp, P]
    lib.CPXLsetintparam.argtypes = [P, I, L]
    lib.CPXLsetdblparam.argtypes = [P, I, D]
    lib.CPXLsetlogfilename.argtypes = [P, ct.c_char_p, ct.c_char_p]
    lib.CPXLlpopt.argtypes = [P, P]
    lib.CPXLgetstat.argtypes = [P, P]
    lib.CPXLgettime.argtypes = [P, ct.POINTER(D)]
    lib.CPXLsolution.argtypes = [P, P, ct.POINTER(I), ct.POINTER(D), dp, dp, dp, dp]
    lib.CPXLgetmethod.argtypes = [P, P]
    lib.CPXLgetitcnt.restype = L; lib.CPXLgetitcnt.argtypes = [P, P]
    lib.CPXLgetbaritcnt.restype = L; lib.CPXLgetbaritcnt.argtypes = [P, P]
    lib.CPXLfreeprob.argtypes = [P, ct.POINTER(P)]
    lib.CPXLcloseCPLEX.argtypes = [ct.POINTER(P)]
    lib.CPXLversionnumber.argtypes = [P, ct.POINTER(I)]
    st = I(0)
    env = lib.CPXLopenCPLEX(ct.byref(st))
    if not env:
        raise RuntimeError(f'CPXopenCPLEX failed {st.value}')
    lp = P(None)
    try:
        lib.CPXLsetlogfilename(env, str(out / f'native_{tag}.log').encode(), b'w')
        lp = P(lib.CPXLcreateprob(env, ct.byref(st), b'lcot'))
        n, mrows = len(c), len(rhs)
        big = 1e20
        ubc = np.where(np.isfinite(ub), ub, big).astype(np.float64)
        beg = np.ascontiguousarray(A_csc.indptr[:-1], dtype=np.int64)
        cnt = np.ascontiguousarray(np.diff(A_csc.indptr), dtype=np.int32)
        ind = np.ascontiguousarray(A_csc.indices, dtype=np.int32)
        val = np.ascontiguousarray(A_csc.data, dtype=np.float64)
        rc = lib.CPXLcopylp(env, lp, n, mrows, 1, np.ascontiguousarray(c, dtype=np.float64),
                            np.ascontiguousarray(rhs, dtype=np.float64), sense, beg, cnt, ind, val,
                            np.ascontiguousarray(lb, dtype=np.float64), ubc, None)
        if rc:
            raise MemoryError(f'CPXcopylp failed {rc}') if rc == 1001 else RuntimeError(f'CPXcopylp failed {rc}')
        lpmethod = dict(cplex_ds=2, cplex_bar=4, cplex_bar_nox=4, cplex_net=3)[method]
        settings = dict(THREADS=1, LPMETHOD=lpmethod, TILIM=limit)
        if method in ('cplex_bar', 'cplex_bar_nox'):
            settings.update(BAREPCOMP=tol, EPRHS=tol, EPOPT=tol)
            if method == 'cplex_bar_nox':
                settings.update(SOLUTIONTYPE=2)    # CPX_NONBASIC_SOLN: no crossover
        elif method == 'cplex_net':
            settings.update(NETEPRHS=tol, NETEPOPT=tol, EPRHS=tol, EPOPT=tol)
        else:
            settings.update(EPRHS=tol, EPOPT=tol)
        for k, v in settings.items():
            r = (lib.CPXLsetintparam(env, CPX_PARAM[k], int(v)) if k in ('THREADS', 'LPMETHOD', 'SOLUTIONTYPE')
                 else lib.CPXLsetdblparam(env, CPX_PARAM[k], float(v)))
            if r:
                raise RuntimeError(f'CPLEX parameter {k} rejected ({r})')
        t0, t1 = D(), D()
        lib.CPXLgettime(env, ct.byref(t0))
        r = lib.CPXLlpopt(env, lp)
        lib.CPXLgettime(env, ct.byref(t1))
        stat = lib.CPXLgetstat(env, lp)
        ver = I(0); lib.CPXLversionnumber(env, ct.byref(ver))
        meta = dict(native_status=int(stat), lpopt_return=int(r), solve_seconds=t1.value - t0.value,
                    limit_hit=stat in (11, 25), version=int(ver.value), settings=settings,
                    actual_method=int(lib.CPXLgetmethod(env, lp)), iterations=int(lib.CPXLgetitcnt(env, lp)),
                    barrier_iterations=int(lib.CPXLgetbaritcnt(env, lp)))
        if r == 1001:
            raise MemoryError('CPLEX out of memory')
        if meta['limit_hit']:
            meta['vectors'] = None
            return meta
        x = np.zeros(n); pi = np.zeros(mrows); slack = np.zeros(mrows); dj = np.zeros(n)
        lpstat, obj = I(0), D(0)
        r2 = lib.CPXLsolution(env, lp, ct.byref(lpstat), ct.byref(obj), x, pi, slack, dj)
        meta['solution_return'] = int(r2)
        meta['vectors'] = None if r2 else (_clean(x), _clean(pi), _clean(dj))
        return meta
    finally:
        if lp.value:
            lib.CPXLfreeprob(env, ct.byref(lp))
        e = P(env); lib.CPXLcloseCPLEX(ct.byref(e))


def cplex(d, method, tol, limit, out, tag):
    eq, _, _ = _rows(d)
    sense = ''.join('E' if e else 'L' for e in eq).encode()
    return cplex_lp(d['A'].tocsc(), d['c'], np.zeros(len(d['c'])), d['ub'], d['rhs'], sense,
                    method, tol, limit, out, tag)


# ------------------------------------------------------------------ HiGHS
def highs(d, method, tol, limit, out, tag):
    import highspy
    h = highspy.Highs()
    try:
        eq, lower, upper = _rows(d)
        A = d['A']
        lp = highspy.HighsLp()
        lp.num_col_ = len(d['c']); lp.num_row_ = A.shape[0]
        lp.col_cost_ = d['c']; lp.col_lower_ = np.zeros(len(d['c'])); lp.col_upper_ = d['ub']
        lp.row_lower_ = lower; lp.row_upper_ = upper
        lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
        lp.a_matrix_.start_ = A.indptr; lp.a_matrix_.index_ = A.indices; lp.a_matrix_.value_ = A.data
        opts = dict(output_flag=True, log_to_console=False, log_file=str(out / f'native_{tag}.log'),
                    threads=1, time_limit=float(limit),
                    primal_feasibility_tolerance=tol, dual_feasibility_tolerance=tol)
        if method == 'highs_pdlp':
            opts.update(solver='pdlp', pdlp_optimality_tolerance=tol)
        else:
            raise ValueError(method)
        for k, v in opts.items():
            if h.setOptionValue(k, v) != highspy.HighsStatus.kOk:
                raise RuntimeError(f'HiGHS option rejected {k}={v}')
        if h.passModel(lp) != highspy.HighsStatus.kOk:
            raise RuntimeError('HiGHS passModel failed')
        t = time.monotonic(); h.run(); wall = time.monotonic() - t
        status = h.modelStatusToString(h.getModelStatus())
        meta = dict(native_status=status, solve_seconds=float(h.getRunTime()), call_wall_seconds=wall,
                    limit_hit='time limit' in status.lower(), version=h.version(),
                    settings={k: v for k, v in opts.items() if k != 'log_file'},
                    defaults_readback=dict(presolve=h.getOptionValue('presolve')[1],
                                           run_crossover=h.getOptionValue('run_crossover')[1]))
        if 'memory' in status.lower():
            raise MemoryError('HiGHS memory')
        s = h.getSolution()
        if meta['limit_hit'] or not (s.value_valid and s.dual_valid):
            meta['vectors'] = None
            return meta
        meta['vectors'] = (_clean(s.col_value), _clean(s.row_dual), _clean(s.col_dual))
        return meta
    finally:
        h.clear()


def highs_capi(d, method, tol, limit, out, tag):
    """HiGHS 1.15.1 source build with CUDA and HiPO, C API.

    highs_hipo: interior point HiPO on the CPU (the pip wheel has no HiPO);
    highs_gpu_pdlp: PDLP, which this build runs on the GPU.
    """
    lib = ct.CDLL(os.environ.get('BIPPA_HIGHS_GPU_LIBRARY', 'libhighs.so'))
    P, I, D = ct.c_void_p, ct.c_int, ct.c_double
    dp = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    ip = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
    lib.Highs_create.restype = P
    lib.Highs_passLp.argtypes = [P, I, I, I, I, I, D, dp, dp, dp, dp, dp, ip, ip, dp]
    lib.Highs_setStringOptionValue.argtypes = [P, ct.c_char_p, ct.c_char_p]
    lib.Highs_setIntOptionValue.argtypes = [P, ct.c_char_p, I]
    lib.Highs_setDoubleOptionValue.argtypes = [P, ct.c_char_p, D]
    lib.Highs_setBoolOptionValue.argtypes = [P, ct.c_char_p, I]
    lib.Highs_run.argtypes = [P]
    lib.Highs_getModelStatus.argtypes = [P]
    lib.Highs_getRunTime.restype = D; lib.Highs_getRunTime.argtypes = [P]
    lib.Highs_getSolution.argtypes = [P, dp, dp, dp, dp]
    lib.Highs_destroy.argtypes = [P]
    lib.Highs_version.restype = ct.c_char_p
    h = lib.Highs_create()
    try:
        eq, lower, upper = _rows(d)
        A = d['A']
        if A.nnz >= 2**31:
            raise MemoryError('HiGHS 32-bit index capacity exceeded')
        n, mrows = len(d['c']), A.shape[0]
        sopt = dict(solver='hipo' if method == 'highs_hipo' else 'pdlp', log_file=str(out / f'native_{tag}.log'))
        dopt = dict(time_limit=float(limit), primal_feasibility_tolerance=tol, dual_feasibility_tolerance=tol)
        dopt['ipm_optimality_tolerance' if method == 'highs_hipo' else 'pdlp_optimality_tolerance'] = tol
        for k, v in sopt.items():
            if lib.Highs_setStringOptionValue(h, k.encode(), v.encode()) != 0:
                raise RuntimeError(f'HiGHS option rejected {k}={v}')
        assert lib.Highs_setIntOptionValue(h, b'threads', 1) == 0
        assert lib.Highs_setBoolOptionValue(h, b'log_to_console', 0) == 0
        for k, v in dopt.items():
            assert lib.Highs_setDoubleOptionValue(h, k.encode(), v) == 0, k
        r = lib.Highs_passLp(h, n, mrows, A.nnz, 2, 1, 0.0, np.ascontiguousarray(d['c'], dtype=np.float64),
                             np.zeros(n), np.ascontiguousarray(d['ub'], dtype=np.float64), lower, upper,
                             np.ascontiguousarray(A.indptr[:-1], dtype=np.int32),
                             np.ascontiguousarray(A.indices, dtype=np.int32),
                             np.ascontiguousarray(A.data, dtype=np.float64))
        if r < 0:
            raise RuntimeError(f'Highs_passLp {r}')
        t = time.monotonic(); lib.Highs_run(h); wall = time.monotonic() - t
        ms = int(lib.Highs_getModelStatus(h))
        # HighsModelStatus: 7 optimal, 13 time limit, 14 iteration limit, 15 unknown, 16 solution limit, 17 interrupt, 18 memory
        meta = dict(native_status=ms, solve_seconds=float(lib.Highs_getRunTime(h)), call_wall_seconds=wall,
                    limit_hit=ms == 13, version=lib.Highs_version().decode(), settings=dict(threads=1, **sopt, **dopt),
                    library=os.environ.get('BIPPA_HIGHS_GPU_LIBRARY', 'libhighs.so'))
        meta['settings'].pop('log_file')
        if ms == 18:
            raise MemoryError('HiGHS memory limit')
        if meta['limit_hit']:
            meta['vectors'] = None
            return meta
        x = np.zeros(n); xd = np.zeros(n); rv = np.zeros(mrows); rd = np.zeros(mrows)
        lib.Highs_getSolution(h, x, xd, rv, rd)
        meta['vectors'] = (_clean(x), _clean(rd), _clean(xd))
        return meta
    finally:
        lib.Highs_destroy(h)


# ------------------------------------------------------------------ MOSEK
def mosek_ipm(d, method, tol, limit, out, tag):
    import mosek
    env = mosek.Env()
    task = env.Task(0, 0)
    try:
        task.linkfiletostream(mosek.streamtype.log, str(out / f'native_{tag}.log'), 0)
        eq, lower, upper = _rows(d)
        t0 = time.monotonic()        # model construction, solve and extraction
        A = d['A'].tocsc(); n, mrows = len(d['c']), A.shape[0]
        task.appendvars(n); task.appendcons(mrows)
        task.putcslice(0, n, d['c'])
        ub = np.asarray(d['ub'], dtype=np.float64)
        fin = np.isfinite(ub)
        bk = [mosek.boundkey.ra if f else mosek.boundkey.lo for f in fin] if not fin.all() else [mosek.boundkey.ra] * n
        task.putvarboundslice(0, n, bk, np.zeros(n), np.where(fin, ub, 0.0))
        task.putconboundslice(0, mrows, [mosek.boundkey.fx if e else mosek.boundkey.up for e in eq],
                              np.where(eq, d['rhs'], 0.0), upper)
        task.putacolslice(0, n, A.indptr[:-1].astype(np.int64), A.indptr[1:].astype(np.int64),
                          A.indices.astype(np.int32), A.data)
        task.putintparam(mosek.iparam.num_threads, 1)
        task.putintparam(mosek.iparam.optimizer, mosek.optimizertype.intpnt)
        task.putdouparam(mosek.dparam.optimizer_max_time, max(1e-3, float(limit) - (time.monotonic() - t0)))
        for par in (mosek.dparam.intpnt_tol_pfeas, mosek.dparam.intpnt_tol_dfeas, mosek.dparam.intpnt_tol_rel_gap):
            task.putdouparam(par, tol)
        if method == 'mosek_ipm_nox':
            task.putintparam(mosek.iparam.intpnt_basis, mosek.basindtype.never)
        trm = task.optimize()
        sol = mosek.soltype.bas if task.solutiondef(mosek.soltype.bas) else mosek.soltype.itr
        meta = dict(native_status=str(task.getsolsta(sol)), termination=str(trm), solution_type=str(sol),
                    solve_seconds=float(task.getdouinf(mosek.dinfitem.optimizer_time)),
                    limit_hit=trm == mosek.rescode.trm_max_time,
                    version='.'.join(map(str, mosek.Env.getversion())),
                    settings=dict(num_threads=1, optimizer='intpnt', intpnt_tol_pfeas=tol, intpnt_tol_dfeas=tol,
                                  intpnt_tol_rel_gap=tol, optimizer_max_time=float(limit),
                                  **(dict(intpnt_basis='never') if method == 'mosek_ipm_nox' else {})),
                    defaults_readback=dict(intpnt_basis=str(task.getintparam(mosek.iparam.intpnt_basis)),
                                           presolve_use=str(task.getintparam(mosek.iparam.presolve_use))))
        if meta['limit_hit']:
            meta['vectors'] = None
            return _charged(meta, t0)
        x = task.getxx(sol); y = task.gety(sol)
        rc = np.asarray(task.getslx(sol)) - np.asarray(task.getsux(sol))
        meta['vectors'] = (_clean(x), _clean(y), _clean(rc))
        return _charged(meta, t0)
    finally:
        task.__exit__(None, None, None); env.__exit__(None, None, None)


# ---------------------------------------------------------- HPR-LP (Julia)
_JULIA = None


def start_julia(out):
    """Start the Julia/HPR-LP server (called in the build phase; start-up is excluded)."""
    global _JULIA
    if _JULIA is None:
        env = dict(os.environ, JULIA_NUM_THREADS='1',
                   CUDA_VISIBLE_DEVICES='', HPRLP_PSLP_DISABLE_ISOLATION='1')
        env.pop('LD_LIBRARY_PATH', None)
        _JULIA = subprocess.Popen([JULIA, '--threads=1', '--project=' + HPR_PROJECT,
                                   str(Path(__file__).with_name('hpr_server.jl'))],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=(out / 'julia_stderr.log').open('a'), text=True, env=env)
        while True:
            line = _JULIA.stdout.readline()
            if not line:
                raise RuntimeError('Julia exited during startup')
            if 'LCOT_READY' in line:
                break


def hpr_cpu(d, method, tol, limit, out, tag):
    """One Julia process per cell; its start-up and HPR's warm-up solve are excluded."""
    start_julia(out)
    eq, lower, upper = _rows(d)
    ac = d['A'].tocsc(); data = out / 'hpr_data'; data.mkdir(exist_ok=True)
    (data / 'dims.txt').write_text(f'{ac.shape[0]} {ac.shape[1]}')
    for name, v in dict(colptr=(ac.indptr + 1).astype(np.int64), rowval=(ac.indices + 1).astype(np.int64),
                        nzval=ac.data, c=d['c'], al=lower, au=upper, lb=np.zeros(len(d['c'])),
                        ub=d['ub']).items():
        np.ascontiguousarray(v).tofile(data / (name + '.bin'))
    _JULIA.stdin.write(f'{data}|{tol}|{limit}\n'); _JULIA.stdin.flush()
    with (out / f'native_{tag}.log').open('a') as f:
        while True:
            line = _JULIA.stdout.readline()
            if not line or 'LCOT_FAILED' in line:
                raise RuntimeError('HPR-LP (Julia) failed; see native log')
            f.write(line)
            if 'LCOT_DONE' in line:
                break
    status, wall, native = (data / 'metrics.txt').read_text().split()[:3]
    meta = dict(native_status=status, solve_seconds=float(native), call_wall_seconds=float(wall),
                limit_hit='TIME' in status.upper(), version='HPR-LP 0.1.7+5 (0f8f150)',
                settings=dict(use_gpu=False, stoptol=tol, time_limit=float(limit), threads=1))
    if meta['limit_hit']:
        meta['vectors'] = None
    else:
        meta['vectors'] = tuple(_clean(np.fromfile(data / (k + '.bin'))) for k in ('x', 'pi', 'rc'))
    for f in data.glob('*.bin'):
        f.unlink()
    return meta


# ------------------------------------------------------------- GPU solvers
def hprc(d, method, tol, limit, out, tag):
    A = d['A']
    if max(A.shape + (A.nnz,)) >= 2**31:
        raise MemoryError('HPR-LP-C 32-bit model indexing exceeded')
    eq, lower, upper = _rows(d)
    lib = ct.CDLL(str(BRIDGE)); fun = lib.lcot_hpr_solve
    ip = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
    dp = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    fun.argtypes = [ct.c_int, ct.c_int, ct.c_int, ip, ip, dp, dp, dp, dp, dp, dp,
                    ct.c_double, ct.c_double, ct.c_double, ct.c_int, dp, dp, dp, dp, ct.c_void_p]
    fun.restype = ct.c_int
    n = len(d['c']); x = np.zeros(n); y = np.zeros(A.shape[0]); z = np.zeros(n); stats = np.zeros(7)
    status = ct.create_string_buffer(64)
    t = time.monotonic()
    code = fun(A.shape[0], n, A.nnz, np.ascontiguousarray(A.indptr, dtype=np.int32),
               np.ascontiguousarray(A.indices, dtype=np.int32), np.ascontiguousarray(A.data, dtype=np.float64),
               lower, upper, np.zeros(n), np.ascontiguousarray(d['ub'], dtype=np.float64),
               np.ascontiguousarray(d['c'], dtype=np.float64), 0.0, tol, float(limit), 1, x, y, z, stats, status)
    wall = time.monotonic() - t
    st = status.value.decode()
    meta = dict(native_status=st, code=code, solve_seconds=wall, hpr_total_time=float(stats[6]), hprc_solve_only=float(stats[0]),
                presolve_seconds=float(stats[5]), time_scope='bridge call wall: model creation + HPR + copy-out',
                time_scope_rule=MODEL_TO_SOLUTION,
                call_wall_seconds=wall, iterations=float(stats[4]), limit_hit='TIME' in st.upper(),
                version='HPR-LP-C 0.1.3 (89d3cc0)', settings=dict(stop_tol=tol, time_limit=float(limit),
                                                                  use_presolve=True))
    if code:
        raise RuntimeError(f'HPR-LP-C bridge code {code} status {st}')
    meta['vectors'] = None if meta['limit_hit'] else (_clean(x), _clean(y), _clean(z))
    return meta


def cupdlpx(d, method, tol, limit, out, tag):
    import cupdlpx as cx
    from importlib.metadata import version
    eq, lower, upper = _rows(d)
    model = cx.Model(objective_vector=np.ascontiguousarray(d['c'], dtype=np.float64), constraint_matrix=d['A'],
                     constraint_lower_bound=lower, constraint_upper_bound=upper,
                     variable_lower_bound=np.zeros(len(d['c'])),
                     variable_upper_bound=np.ascontiguousarray(d['ub'], dtype=np.float64))
    params = dict(time_sec_limit=float(limit), eps_optimal_relative=tol, eps_feasible_relative=tol, verbose=False)
    model.setParams(**params)
    t = time.monotonic(); model.optimize(); wall = time.monotonic() - t
    st = str(model.StatusName)
    meta = dict(native_status=st, solve_seconds=wall, cupdlpx_runtime_only=float(model.Runtime), call_wall_seconds=wall,
                time_scope='wall time of model.optimize()',
                iterations=int(model.IterCount), limit_hit='TIME' in st.upper(), version=version('cupdlpx'),
                settings=params, defaults_readback=dict(presolve=model.getParam('presolve')))
    if meta['limit_hit'] or model.X is None:
        meta['vectors'] = None
    else:
        meta['vectors'] = (_clean(model.X), _clean(model.Pi), _clean(model.RC))
    return meta


def cuopt(d, method, tol, limit, out, tag):
    from cuopt.linear_programming.data_model import DataModel
    from cuopt.linear_programming.solver import Solve
    from cuopt.linear_programming.solver_settings import SolverSettings, SolverMethod
    from importlib.metadata import version
    eq, lower, upper = _rows(d)
    A = d['A']
    if A.nnz >= 2**31:
        raise MemoryError('cuOpt 32-bit index capacity exceeded')
    dm = DataModel()
    dm.set_csr_constraint_matrix(np.ascontiguousarray(A.data, dtype=np.float64),
                                 np.ascontiguousarray(A.indices, dtype=np.int32),
                                 np.ascontiguousarray(A.indptr, dtype=np.int32))
    dm.set_constraint_lower_bounds(lower); dm.set_constraint_upper_bounds(upper)
    dm.set_objective_coefficients(np.ascontiguousarray(d['c'], dtype=np.float64))
    dm.set_variable_lower_bounds(np.zeros(len(d['c'])))
    dm.set_variable_upper_bounds(np.ascontiguousarray(d['ub'], dtype=np.float64))
    s = SolverSettings()
    s.set_parameter('method', SolverMethod.Barrier if method == 'cuopt_bar' else SolverMethod.PDLP)
    s.set_parameter('num_cpu_threads', 1)
    s.set_parameter('time_limit', float(limit))
    s.set_parameter('log_file', str(out / f'native_{tag}.log'))
    s.set_optimality_tolerance(tol)
    readback = {k: s.get_parameter(k) for k in ('method', 'crossover', 'presolve', 'pdlp_precision',
                                                'num_cpu_threads', 'absolute_primal_tolerance',
                                                'relative_primal_tolerance', 'absolute_dual_tolerance',
                                                'relative_dual_tolerance', 'absolute_gap_tolerance',
                                                'relative_gap_tolerance', 'time_limit')}
    t = time.monotonic(); sol = Solve(dm, s); wall = time.monotonic() - t
    st = sol.get_termination_status().name
    meta = dict(native_status=st, solve_seconds=wall, cuopt_solve_time=float(sol.get_solve_time()), call_wall_seconds=wall,
                time_scope='wall time of Solve()', time_scope_rule=MODEL_TO_SOLUTION,
                limit_hit='TIME' in st.upper(), version=version('cuopt-cu12'),
                settings={k: (str(v) if not isinstance(v, (int, float, bool)) else v) for k, v in readback.items()},
                solved_by=str(sol.get_solved_by()))
    for k in ('get_error_status', 'get_error_message'):
        if hasattr(sol, k):
            try:
                meta[k[4:]] = str(getattr(sol, k)())
            except Exception as exc:
                meta[k[4:]] = repr(exc)
    try:
        x = np.asarray(sol.get_primal_solution(), dtype=np.float64)
        y = np.asarray(sol.get_dual_solution(), dtype=np.float64)
        r = np.asarray(sol.get_reduced_cost(), dtype=np.float64)
    except Exception as exc:
        meta['vectors'] = None; meta['extract_error'] = repr(exc)
        return meta
    meta['vectors'] = None if (meta['limit_hit'] or len(x) != len(d['c'])) else (_clean(x), _clean(y), _clean(r))
    return meta


def ortools_pdlp(d, method, tol, limit, out, tag):
    """PDLP from OR-Tools 9.15.6755, one thread,
    eps_optimal_absolute = eps_optimal_relative = tol, time_sec_limit = remaining budget; the iterate at the time limit
    is kept (evaluated, cell TL). Same assembled LP as the other LP methods."""
    import subprocess
    work = out / f'pdlp_{tag}'; work.mkdir(parents=True, exist_ok=True)
    eq, _, _ = _rows(d); A = d['A'].tocsr()
    np.savez(work / 'lp.npz', data=A.data, indices=A.indices, indptr=A.indptr, shape=np.array(A.shape), c=d['c'],
             rhs=np.asarray(d['rhs'], np.float64), eq=eq, ub=np.asarray(d['ub'], np.float64), tol=tol, limit=float(limit))
    t = time.monotonic()
    with (work / 'log.txt').open('w') as f:
        rc = subprocess.run([os.environ.get('BIPPA_PYTHON_ORTOOLS', sys.executable), '-I', str(Path(__file__).with_name('ot') / 'ot_py310.py'),
                             'pdlp', str(work)], stdout=f, stderr=subprocess.STDOUT).returncode
    (work / 'lp.npz').unlink(missing_ok=True)
    s = json.loads((work / 'result.json').read_text())
    meta = dict(native_status=s['status'], solve_seconds=float(s['seconds']), limit_hit=s['status'] == 'TERMINATION_REASON_TIME_LIMIT',
                child_returncode=rc, call_wall_seconds=time.monotonic() - t, iterations=s['iterations'],
                version='OR-Tools PDLP ' + s['version'], settings=s['settings'], time_scope='solve_log.solve_time_sec')
    meta['iterate_at_limit'] = meta['limit_hit']
    x, y, r = (np.load(work / f'{k}.npy') for k in ('x', 'y', 'rc'))
    for k in ('x', 'y', 'rc'):
        (work / f'{k}.npy').unlink()
    meta['vectors'] = (_clean(x), _clean(y), _clean(r)) if len(x) == len(d['c']) else None
    return meta


LP_METHODS = dict(
    ortools_pdlp=('cpu', ortools_pdlp),
    gurobi_bar=('cpu', gurobi), gurobi_ds=('cpu', gurobi), gurobi_pdhg=('cpu', gurobi),
    cplex_bar=('cpu', cplex), cplex_ds=('cpu', cplex), mosek_ipm=('cpu', mosek_ipm),
    gurobi_bar_nox=('cpu', gurobi), cplex_bar_nox=('cpu', cplex), mosek_ipm_nox=('cpu', mosek_ipm),
    highs_hipo=('cpu', highs_capi), highs_pdlp=('cpu', highs), hpr_cpu=('cpu', hpr_cpu),
    hprc=('gpu', hprc), cupdlpx=('gpu', cupdlpx), gurobi_pdhg_gpu=('gpu', gurobi), gurobi_pdhg_nox=('cpu', gurobi), gurobi_pdhg_gpu_nox=('gpu', gurobi),
    cuopt_pdlp=('gpu', cuopt), cuopt_bar=('gpu', cuopt), highs_gpu_pdlp=('gpu', highs_capi))
