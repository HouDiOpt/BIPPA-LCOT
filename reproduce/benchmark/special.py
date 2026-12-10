"""Network simplex and literature (MATLAB) comparators for S1/S2 (bounds only).

These methods receive the dense data (a, b, C, U = cap*a*b^T) instead of the
assembled LP. Each returns the same metadata dict as adapters.py, with
'solution' = (P, alpha, beta) in the evaluator convention
raw = C + alpha + beta (so alpha = -f, beta = -g for potentials with
C - f - g >= 0 at untouched entries); Theta := max{-raw, 0} on U.
"""
import os, time, subprocess
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
LEMON_BIN = dict(lemon_net=Path(os.environ.get('BIPPA_LEMON_NET', HERE / 'lemon_int_bridge')),
                 lemon_cs=Path(os.environ.get('BIPPA_LEMON_CS', HERE / 'lemon_cs_bridge')))
MATLAB = os.environ.get('BIPPA_MATLAB', 'matlab')
MATLAB_SRC = HERE / 'matlab'
# Entropy parameters for the MATLAB adapters.
EPS = dict(ieppa=5e-2, dykstra=1e-2, dykstra_stab=1e-4, benamou=2e-3)


def dense_data(pb):
    m, n = pb.shape
    C = np.ascontiguousarray(pb.cost.block(0, m), dtype=np.float64)
    if plain_ot(pb):       # plain OT: U = 2 min(a_i, b_j) is never attained (P_ij <= min(a_i, b_j))
        U = 2.0 * np.minimum(pb.a[:, None], pb.b[None, :])
    else:
        U = pb.cap_product * pb.a[:, None] * pb.b[None, :]
    return np.asarray(pb.a, dtype=np.float64), np.asarray(pb.b, dtype=np.float64), C, U


def plain_ot(pb):
    return not pb.rows and not pb.cap_product and not len(pb.cap_i)


def network_ready(pb):
    if pb.rows or not (pb.cap_product or plain_ot(pb)):
        raise ValueError('network/literature adapters are for S1/S2 (bounds only) and plain OT')


def lemon(pb, method, tol, limit, out, tag, data=None):
    """LEMON 1.3.1 NetworkSimplex (ListDigraph, default pivot rule) in exact integer arithmetic.

    The bridge times run() with steady_clock. Supplies/capacities are floored at scale 1e30
    (int128, exact balance restored on the largest entry), costs rounded at 1e12 (int64);
    the returned point is evaluated on the original floating instance. LEMON has no
    tolerance or time-limit parameter; the guardian enforces the time limit.
    lemon_cs: lemon_cs_bridge.cpp, identical except that CostScaling (default
    PARTIAL_AUGMENT, factor 16) replaces NetworkSimplex; same scaling, rounding and potentials.
    """
    a, b, C, U = data
    m, n = len(a), len(b)
    work = out / f'lemon_{tag}'; work.mkdir(exist_ok=True)
    with (work / 'network.bin').open('wb') as f:
        np.asarray([m, n], dtype=np.int64).tofile(f); a.tofile(f); b.tofile(f)
        for i in range(0, m, 64):
            np.stack([C[i:i + 64], U[i:i + 64]], axis=-1).astype(np.float64).tofile(f)
    with (out / f'native_{tag}.log').open('w') as log:
        r = subprocess.run([str(LEMON_BIN[method]), str(work)], stdout=log, stderr=subprocess.STDOUT)
    if r.returncode == 4:
        raise MemoryError('LEMON allocation failed')
    if r.returncode not in (0, 2):
        raise RuntimeError(f'LEMON bridge exit {r.returncode}: ' + (out / f'native_{tag}.log').read_text()[-300:])
    status, sec = (work / 'metrics.txt').read_text().split()[:2]
    meta = dict(native_status=status, solve_seconds=float(sec), limit_hit=False, version='LEMON 1.3.1',
                settings=dict(graph='ListDigraph', flow='int128 at scale 1e30', cost='int64 at scale 1e12',
                              **(dict(pivot='BLOCK_SEARCH (default)') if method == 'lemon_net' else
                                 dict(algorithm='CostScaling', method='PARTIAL_AUGMENT (default)', factor=16))))
    (work / 'network.bin').unlink()
    if status != 'OPTIMAL':
        meta['solution'] = None
        return meta
    v = np.fromfile(work / 'lemon_solution.bin'); (work / 'lemon_solution.bin').unlink()
    # LEMON reduced cost c_uv + pi_u - pi_v: alpha = pi(source), beta = -pi(target).
    meta['solution'] = (v[:m * n].reshape(m, n), v[m * n:m * n + m].copy(), -v[m * n + m:].copy())
    return meta


def cplex_net(pb, method, tol, limit, out, tag, data=None):
    """CPLEX network simplex (LPMETHOD=3) on the transportation LP in flow units N P."""
    from scipy import sparse
    from adapters import cplex_lp
    a, b, C, U = data
    m, n = len(a), len(b); N = float(m * n)
    k = np.arange(m * n)
    A = sparse.csc_matrix((np.ones(2 * m * n), (np.r_[k // n, m + k % n], np.r_[k, k])), shape=(m + n, m * n))
    meta = cplex_lp(A, C.ravel(), np.zeros(m * n), (N * U).ravel(), N * np.r_[a, b], b'E' * (m + n),
                    'cplex_net', tol, limit, out, tag)
    v = meta.pop('vectors')
    if v is None:
        meta['solution'] = None
        return meta
    x, pi, dj = v
    meta['solution'] = (x.reshape(m, n) / N, -pi[:m], -pi[m:])
    return meta


def matlab_method(pb, method, tol, limit, out, tag, data=None):
    """iEPPA / Dykstra / stabilized Dykstra (Chu-Liang-Toh-Yang package) and Benamou et al. 2015.

    Solve time is MATLAB tic/toc around the solver call (MATLAB start-up and data
    loading excluded). The guardian enforces the time limit (these codes have none).
    """
    a, b, C, U = data
    m, n = len(a), len(b)
    env = dict(os.environ)
    wrapper = {'dykstra': 'dykstra_lcot.m', 'dykstra_stab': 'stabilized_dykstra_lcot.m',
               'benamou': 'ConstrainedOT_lcot.m'}.get(method)
    if wrapper:
        directory = Path(env.get('BIPPA_MATLAB_WRAPPERS') or MATLAB_SRC / 'wrappers').resolve()
        if not (directory / wrapper).is_file():
            raise FileNotFoundError(f'{directory / wrapper} is missing. Run {MATLAB_SRC / "make_wrappers.py"}.')
        env['BIPPA_MATLAB_WRAPPERS'] = str(directory)
    work = out / f'matlab_{tag}'; work.mkdir(exist_ok=True)
    a.tofile(work / 'a.bin'); b.tofile(work / 'b.bin')
    np.asfortranarray(C).T.ravel().tofile(work / 'C.bin'); np.asfortranarray(U).T.ravel().tofile(work / 'U.bin')
    (work / 'params.txt').write_text(f'{method}\n{m}\n{n}\n{tol!r}\n{EPS[method]!r}\n')
    cmd = [MATLAB, *os.environ.get('BIPPA_MATLAB_LICENSE_ARGS', '').split(), '-singleCompThread', '-nodisplay', '-batch',
           f"addpath('{MATLAB_SRC}'); lcot_matlab_driver('{work}')"]
    with (out / f'native_{tag}.log').open('w') as log:
        r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=work, env=env)
    text = (out / f'native_{tag}.log').read_text(errors='replace')
    if r.returncode or not (work / 'meta.txt').exists():
        if 'Out of memory' in text or 'out of memory' in text:
            raise MemoryError('MATLAB out of memory')
        raise RuntimeError(f'MATLAB exit {r.returncode}: {text[-400:]}')
    lines = (work / 'meta.txt').read_text().splitlines()
    meta = dict(native_status=lines[2], solve_seconds=float(lines[0]), iterations=float(lines[1]),
                limit_hit=False, version=lines[3],
                settings=dict(stoptol=tol, epsilon=EPS[method], threads='-singleCompThread',
                              maxiter='unbounded (time limit only)'))
    P = np.fromfile(work / 'P.bin').reshape(n, m).T
    meta['solution'] = (np.ascontiguousarray(P), np.fromfile(work / 'alpha.bin'), np.fromfile(work / 'beta.bin'))
    for f in work.glob('*.bin'):
        f.unlink()
    return meta


SPECIAL_METHODS = dict(lemon_net=('cpu', lemon), lemon_cs=('cpu', lemon), cplex_net=('cpu', cplex_net),
                       ieppa=('cpu', matlab_method), dykstra=('cpu', matlab_method),
                       dykstra_stab=('cpu', matlab_method), benamou=('cpu', matlab_method))
from ot_methods import OT_METHODS      # plain-OT comparators
SPECIAL_METHODS.update(OT_METHODS)
