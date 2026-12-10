"""Deterministic LCOT stress instances."""

from itertools import product

import numpy as np
from scipy.optimize import linprog

from bippa import RowwiseConstraint, SideConstraint


_SWEEP1 = tuple(product(((4, 6), (20, 30), (40, 60)),
                        (None, 2.0), (1.0, 0.99, 0.95), range(4)))
_SWEEP3 = tuple((k, seed) for k, count in ((1, 48), (2, 32)) for seed in range(count))

# The sweep grids contain only feasible inequalities and random costs.
# Extend the scalar family with plain OT, a scaled equality, and tied costs.
_EXTRA = ("plain-ot", "scaled-eq", "duplicate-costs")
_EXTRA_START = len(_SWEEP1) + len(_SWEEP3)
ALL_CASE_IDS = tuple(range(_EXTRA_START + len(_EXTRA)))
DEFAULT_CASE_IDS = (
    _SWEEP1.index(((4, 6), None, 1.0, 0)),
    _SWEEP1.index(((20, 30), 2.0, 0.99, 0)),
    _SWEEP1.index(((40, 60), None, 0.95, 3)),
    len(_SWEEP1) + _SWEEP3.index((1, 13)),
    len(_SWEEP1) + _SWEEP3.index((2, 13)),
    *range(_EXTRA_START, len(ALL_CASE_IDS)),
)
# Rowwise GPU seeds, plus one scalar
# inequality with and without caps.
GPU_CASE_IDS = (
    DEFAULT_CASE_IDS[0], DEFAULT_CASE_IDS[1],
    *(len(_SWEEP1) + _SWEEP3.index(pair) for pair in ((1, 13), (1, 17), (2, 13))),
)


def case_name(case_id):
    if case_id < len(_SWEEP1):
        (m, n), cap, factor, seed = _SWEEP1[case_id]
        label = f"sweep1-{m}x{n}-cap{cap}-factor{factor}-seed{1000 * m + seed}"
    elif case_id < _EXTRA_START:
        k, seed = _SWEEP3[case_id - len(_SWEEP1)]
        label = f"sweep3-4x6-cap2-k{k}-seed{seed}"
    else:
        label = _EXTRA[case_id - _EXTRA_START]
    return f"case{case_id:03d}-{label}"


def make_case(case_id):
    """Return solve inputs for an integer from ALL_CASE_IDS."""
    if case_id < len(_SWEEP1):
        (m, n), cap, factor, seed = _SWEEP1[case_id]
        cost, a, b, rng = _random_ot(m, n, 1000 * m + seed)
        coefficients = -(cost / 10 + rng.uniform(-.02, .02, cost.shape))
        rhs = factor * float(np.sum(coefficients * np.outer(a, b)))
        return dict(cost=cost, a=a, b=b, upper_factor=cap,
                    side=(SideConstraint(coefficients, rhs, "le"),))
    if case_id < _EXTRA_START:
        return _rowwise(*_SWEEP3[case_id - len(_SWEEP1)])

    family = _EXTRA[case_id - _EXTRA_START]
    cost, a, b, rng = _random_ot(4, 6, case_id)
    problem = dict(cost=cost, a=a, b=b)
    if family == "scaled-eq":
        coefficients = 1e-3 * rng.uniform(-1, 1, cost.shape)
        rhs = float(np.sum(coefficients * np.outer(a, b)))
        problem.update(upper_factor=2.0, side=(SideConstraint(coefficients, rhs, "eq"),))
    elif family == "duplicate-costs":
        cost[:] = 3 + np.floor(cost - 3) % 2
        cost[:, 1] = cost[:, 0]
    return problem


def _random_ot(m, n, seed):
    rng = np.random.default_rng(seed)
    cost = 3 + 6 * rng.random((m, n))
    a = rng.random(m) + .5
    a /= a.sum()
    b = rng.random(n) + .5
    b /= b.sum()
    return cost, a, b, rng


def _rowwise(k, seed):
    rng = np.random.default_rng(seed)
    cost = 3 + 6 * rng.random((4, 6))
    a = np.array([1, 2, 2, 3]) / 8
    b = np.array([1, 1, 2, 1, 2, 1]) / 8
    independent = np.outer(a, b)
    V = rng.uniform(-1, 1, (6, k))
    X = rng.uniform(-.2, .2, (4, k))
    problem = dict(cost=cost, a=a, b=b, upper_factor=2.0)
    optimum = highs_reference(problem).x.reshape(cost.shape)
    start = independent @ V - independent.sum(axis=1)[:, None] * X
    finish = optimum @ V - optimum.sum(axis=1)[:, None] * X
    gain = finish - start
    margin = .05 * a[:, None]
    rhs = np.where(gain > margin, start + .6 * gain, start + margin)
    return dict(problem, side=(RowwiseConstraint(V, X, rhs, "le"),))


def highs_reference(problem):
    """Solve the explicit LP, including the product bounds and side rows."""
    cost, a, b = (problem[key] for key in ("cost", "a", "b"))
    m, n = cost.shape
    equality = list(np.kron(np.eye(m), np.ones((1, n))))
    equality.extend(np.kron(np.ones((1, m)), np.eye(n)))
    eq_rhs = list(np.r_[a, b])
    inequality, le_rhs = [], []
    for row in problem.get("side", ()):
        if isinstance(row, RowwiseConstraint):
            for i, k in np.ndindex(row.rhs.shape):
                coefficients = np.zeros_like(cost)
                coefficients[i] = row.V[:, k] - row.X[i, k]
                inequality.append(coefficients.ravel())
                le_rhs.append(row.rhs[i, k])
        elif row.sense == "eq":
            equality.append(row.coefficients.ravel())
            eq_rhs.append(row.rhs)
        else:
            inequality.append(row.coefficients.ravel())
            le_rhs.append(row.rhs)

    cap = problem.get("upper_factor")
    bounds = (0, None)
    if cap is not None:
        upper = cap * np.outer(a, b) / a.sum()
        bounds = np.column_stack((np.zeros(cost.size), upper.ravel()))
    result = linprog(cost.ravel(), A_eq=equality, b_eq=eq_rhs,
                     A_ub=inequality or None, b_ub=le_rhs or None,
                     bounds=bounds, method="highs")
    assert result.success, result.message
    return result
