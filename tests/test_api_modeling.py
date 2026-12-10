import os

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, issparse

from bippa import LowRankConstraint, RowwiseConstraint, SideConstraint, solve


TOL = 1e-8
OPTIONS = {"tol": TOL, "time_limit": 20, "verbose": 0}


def _problem(mass=1):
    return {
        "cost": 3 + 6 * np.random.default_rng(482).random((4, 6)),
        "a": mass * np.array([1, 2, 2, 3]) / 8,
        "b": mass * np.array([1, 1, 2, 1, 2, 1]) / 8,
    }


def _independent(problem):
    a, b = problem["a"], problem["b"]
    return np.outer(a, b / a.sum())


def _caps(problem):
    if "upper_factor" in problem:
        return problem["upper_factor"] * _independent(problem)
    return problem.get("upper")


def _unconstrained(problem):
    """Optimal plan without side rows, from the explicit LP."""
    cost, a, b = (problem[key] for key in ("cost", "a", "b"))
    m, n = cost.shape
    upper = _caps(problem)
    upper = np.full_like(cost, np.inf) if upper is None else upper
    equality = np.vstack((np.kron(np.eye(m), np.ones((1, n))), np.kron(np.ones((1, m)), np.eye(n))))
    answer = linprog(cost.ravel(), A_eq=equality, b_eq=np.r_[a, b],
                     bounds=np.column_stack((np.zeros(cost.size), upper.ravel())), method="highs")
    assert answer.success, answer.message
    return answer.x.reshape(m, n)


def _targets(seed, optimum, values):
    """Right-hand sides that cut off the unconstrained optimum but keep the
    strictly feasible independent plan feasible (active, not degenerate)."""
    start, stop = values(seed), values(optimum)
    return start + .6 * (stop - start)


def _oriented(matrix, seed, optimum, sense):
    # Orient the row so that it restricts the unconstrained optimum.
    gain = np.sum(matrix * optimum) - np.sum(matrix * seed)
    return -matrix if (gain < 0) == (sense == "le") else matrix


def _product(explicit=False):
    problem = _problem(3.7)
    seed = _independent(problem)
    if explicit:
        problem["upper"] = 1.75 * seed
    else:
        problem["upper_factor"] = 1.75
    matrix = np.random.default_rng(125).uniform(-1, 1, seed.shape)
    optimum = _unconstrained(problem)
    matrix = _oriented(matrix, seed, optimum, "le")
    rhs = _targets(seed, optimum, lambda plan: np.sum(matrix * plan))
    problem["side"] = (SideConstraint(matrix, rhs, "le"),)
    return problem


def _ge(sparse=False, general_upper=False):
    problem = _problem(3.7 if general_upper else 1)
    seed = _independent(problem)
    if general_upper:
        upper = seed * 1.75
        upper[0, 1] = np.inf
        upper[1, 2] = 1.25 * seed[1, 2]
        problem["upper"] = upper
    matrix = np.random.default_rng(147).uniform(-1, 1, seed.shape)
    optimum = _unconstrained(problem)
    matrix = _oriented(matrix, seed, optimum, "ge")
    rhs = _targets(seed, optimum, lambda plan: np.sum(matrix * plan))
    problem["side"] = (SideConstraint(csr_matrix(matrix) if sparse else matrix, rhs, "ge"),)
    return problem


def _rowwise(k, bounded, sense="le", m=4):
    problem = _problem()
    if m == 2:
        problem["a"] = np.array([.375, .625])
        problem["cost"] = problem["cost"][:m]
    if bounded:
        problem["upper_factor"] = 2
    seed = _independent(problem)
    rng = np.random.default_rng(33)
    V = rng.uniform(-1, 1, (problem["cost"].shape[1], k))
    X = rng.uniform(-.2, .2, (m, k))
    optimum = _unconstrained(problem)
    values = lambda plan: plan @ V - plan.sum(1)[:, None] * X
    gain = values(optimum) - values(seed)
    if sense == "ge":
        gain = -gain
    # Rows that the optimum already satisfies get a margin and stay inactive.
    margin = .05 * problem["a"][:, None]
    rhs = np.where(gain > margin, _targets(seed, optimum, values),
                   values(seed) + (margin if sense == "le" else -margin))
    problem["side"] = (RowwiseConstraint(V, X, rhs, sense),)
    return problem


def _low_rank():
    problem = _problem()
    seed = _independent(problem)
    F = np.array([[1., -.5, 0., .5], [0., 1., -.5, 1.]])
    G = np.array([[1., 0., 2., -1., 0., .5], [-1., 1., .5, .5, 2., 0.]])
    rows = tuple(f @ seed @ g for f, g in zip(F, G))
    scalar = SideConstraint(np.eye(*seed.shape), 0.8, "le")
    problem["side"] = (scalar, LowRankConstraint(F, G, rows))
    return problem


def _expand(problem):
    cost, a, b = (problem[key] for key in ("cost", "a", "b"))
    m, n = cost.shape
    upper = problem.get("upper")
    if "upper_factor" in problem:
        upper = problem["upper_factor"] * np.outer(a, b / a.sum())
    if upper is None:
        upper = np.full_like(cost, np.inf)
    rows = []
    for row in problem.get("side", ()):
        if isinstance(row, RowwiseConstraint):
            for i, t in np.ndindex(np.shape(row.rhs)):
                matrix = np.zeros_like(cost)
                matrix[i] = row.V[:, t] - row.X[i, t]
                rows.append((matrix, row.rhs[i, t], row.sense))
        elif isinstance(row, LowRankConstraint):
            rows.extend((np.outer(f, g), rhs, row.sense)
                        for f, g, rhs in zip(row.F, row.G, row.rhs))
        else:
            matrix = row.coefficients.toarray() if issparse(row.coefficients) else row.coefficients
            rows.append((matrix, row.rhs, row.sense))

    equality = list(np.kron(np.eye(m), np.ones((1, n))))
    equality.extend(np.kron(np.ones((1, m)), np.eye(n)))
    eq_rhs = list(np.r_[a, b])
    inequality, ineq_rhs = [], []
    for matrix, rhs, sense in rows:
        if sense == "eq":
            equality.append(matrix.ravel())
            eq_rhs.append(rhs)
        else:
            sign = -1 if sense == "ge" else 1
            inequality.append(sign * matrix.ravel())
            ineq_rhs.append(sign * rhs)
    reference = linprog(cost.ravel(), A_eq=equality, b_eq=eq_rhs,
                        A_ub=inequality or None, b_ub=ineq_rhs or None,
                        bounds=np.column_stack((np.zeros(cost.size), upper.ravel())),
                        method="highs")
    assert reference.success, reference.message
    return reference.fun, upper, rows


def _check(problem, result, *, active=False):
    reference, upper, rows = _expand(problem)
    cost, a, b = (problem[key] for key in ("cost", "a", "b"))
    plan, duals = result.plan, result.duals
    assert result.status == "optimal" and result.certified, result.residuals
    assert result.objective == pytest.approx(reference, rel=1e-6, abs=0)
    assert result.objective == pytest.approx(np.sum(cost * plan), rel=1e-12)
    assert duals["alpha"].shape == a.shape and duals["beta"].shape == b.shape
    side = problem.get("side", ())
    if any(not isinstance(row, SideConstraint) for row in side):
        assert isinstance(duals["w"], list) and len(duals["w"]) == len(side)
        assert [value.shape for value in duals["w"]] == [np.shape(row.rhs) for row in side]
        w = np.concatenate([value.ravel() for value in duals["w"]])
    else:
        w = duals["w"]
        assert isinstance(w, np.ndarray) and w.shape == (len(side),)
    reduced = cost + duals["alpha"][:, None] + duals["beta"][None, :]
    errors, active_duals = [], []
    threshold = 1e-5 * np.max(np.abs(cost))
    for (matrix, rhs, sense), multiplier in zip(rows, w):
        reduced += multiplier * matrix
        error = np.sum(matrix * plan) - rhs
        if sense != "eq":
            sign = -1 if sense == "ge" else 1
            assert sign * multiplier >= -threshold
            assert abs(multiplier * error) <= threshold
            active_duals.append(sign * multiplier)
            error = max(sign * error, 0)
        errors.append(error)
    if active:
        assert max(active_duals) > threshold
    margin = 100 * TOL
    near_lower = (upper > 0) & (plan <= margin)
    near_upper = (upper > 0) & (plan >= upper - margin)
    interior = (upper > 0) & ~near_lower & ~near_upper
    assert np.all(reduced[near_lower] >= -threshold)
    assert np.all(reduced[near_upper] <= threshold)
    distance = np.minimum(plan, upper - plan)
    assert np.all(np.abs(reduced[interior]) * distance[interior] <= 1e-7 * np.max(np.abs(cost)))

    finite = np.isfinite(upper)
    limits = upper[finite]
    marginal_error = np.r_[plan.sum(1) - a, plan.sum(0) - b]
    eta_p = max(np.linalg.norm(marginal_error) / (1 + np.linalg.norm(np.r_[a, b])),
                np.linalg.norm(errors) / (1 + np.linalg.norm([rhs for _, rhs, _ in rows])),
                np.linalg.norm(np.maximum(plan[finite] - limits, 0)) / (1 + np.linalg.norm(limits)),
                np.linalg.norm(np.minimum(plan, 0)) / (1 + np.linalg.norm(plan)))
    dobj = (-a @ duals["alpha"] - b @ duals["beta"]
            - np.dot(w, [rhs for _, rhs, _ in rows])
            - np.sum(limits * np.maximum(-reduced[finite], 0)))
    eta_g = abs(result.objective - dobj) / (1 + abs(result.objective) + abs(dobj))
    assert result.residuals["eta_p"] == pytest.approx(eta_p, abs=1e-10, rel=0)
    assert result.residuals["eta_g"] == pytest.approx(eta_g, abs=1e-10, rel=0)


def test_nonunit_ot():
    problem = _problem(3.7)
    _check(problem, solve(**problem, **OPTIONS))


@pytest.mark.parametrize("explicit", [False, True])
def test_nonunit_product(explicit):
    problem = _product(explicit)
    result = solve(**problem, **OPTIONS)
    assert result.backend == "bippa"
    _check(problem, result, active=True)


@pytest.mark.parametrize("sparse,general_upper", [(False, False), (True, False), (False, True)])
def test_ge(sparse, general_upper):
    problem = _ge(sparse, general_upper)
    _check(problem, solve(**problem, **OPTIONS), active=True)


def test_sparse_coefficient_equality():
    problem = _low_rank()
    row = problem["side"][1]
    problem["side"] = (SideConstraint(csr_matrix(np.outer(row.F[0], row.G[0])), row.rhs[0]),)
    _check(problem, solve(**problem, **OPTIONS))


@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("bounded", [False, True])
def test_rowwise(k, bounded):
    problem = _rowwise(k, bounded)
    _check(problem, solve(**problem, **OPTIONS), active=True)


def test_rowwise_ge():
    problem = _rowwise(1, True, "ge")
    _check(problem, solve(**problem, **OPTIONS))


def test_low_rank():
    problem = _low_rank()
    _check(problem, solve(**problem, **OPTIONS))


@pytest.mark.parametrize("make", [_product, lambda: _rowwise(1, False), lambda: _rowwise(2, True)],
                         ids=["nonunit-product", "unbounded-rowwise", "bounded-rowwise"])
def test_sparse_plan(make):
    problem = make()
    dense = solve(**problem, **OPTIONS)
    sparse = solve(**problem, plan_format="sparse", **OPTIONS)
    assert dense.certified and sparse.certified
    assert isinstance(sparse.plan, csr_matrix)
    np.testing.assert_allclose(sparse.plan.toarray(), dense.plan, atol=1e-14, rtol=0)


def test_fixed_plan_nonunit():
    problem = _problem(3.7)
    plan = _independent(problem)
    V, X = np.arange(6.)[:, None], np.arange(4.)[:, None]
    problem["side"] = (RowwiseConstraint(V, X, plan @ V - problem["a"][:, None] * X),)
    result = solve(**problem, upper_factor=1, plan_format="sparse", **OPTIONS)
    assert result.status == "optimal" and result.duals is None
    assert isinstance(result.plan, csr_matrix)
    np.testing.assert_allclose(result.plan.toarray(), plan, rtol=0, atol=1e-15)


@pytest.mark.parametrize("make", [lambda: _rowwise(1, False), _low_rank])
def test_general_upper_rejects_families(make):
    problem = make()
    upper = np.full_like(problem["cost"], 0.3)
    upper[0, 0] = np.inf
    with pytest.raises(ValueError, match="general upper bounds.*SideConstraint"):
        solve(**problem, upper=upper, **OPTIONS)


def test_invalid_modeling_options():
    problem = _problem(3.7)
    with pytest.raises(ValueError, match="equal finite total mass"):
        solve(**dict(problem, b=1.01 * problem["b"]), **OPTIONS)
    with pytest.raises(ValueError, match="plan_format"):
        solve(**problem, plan_format="coo", **OPTIONS)
    with pytest.raises(ValueError, match="RowwiseConstraint"):
        solve(**problem, side=(RowwiseConstraint([[1.]], [[2.]], [[3.]]),), **OPTIONS)
    with pytest.raises(ValueError, match="LowRankConstraint"):
        solve(**problem, side=(LowRankConstraint([[1.]], [[2.]], [3.]),), **OPTIONS)
    n = 300
    large = {"cost": np.ones((n, n)), "a": np.full(n, 1 / n), "b": np.full(n, 1 / n)}
    family = RowwiseConstraint(np.ones((n, 6)), np.zeros((n, 6)), np.ones((n, 6)), "le")
    with pytest.raises(ValueError, match="expand to 1800 scalar rows"):
        solve(**large, side=(family,), **OPTIONS)
    with pytest.raises(ValueError, match="unbounded GPU.*four scalar rows"):
        solve(**_rowwise(2, False), device="gpu", **OPTIONS)


@pytest.mark.parametrize("make", [_product, lambda: _rowwise(1, True), lambda: _rowwise(2, True),
                                  lambda: _rowwise(1, False), lambda: _rowwise(2, False, m=2)],
                         ids=["product", "bounded-k1", "bounded-k2", "unbounded-k1", "unbounded-k2"])
def test_gpu_modeling(make):
    if not os.environ.get("BIPPA_TEST_GPU"):
        pytest.skip("Set BIPPA_TEST_GPU to exercise the GPU worker")
    pytest.importorskip("cupy")
    problem = make()
    _check(problem, solve(**problem, **dict(OPTIONS, device="gpu", time_limit=600)), active=True)


def test_fixed_plan_certifies_stacked_side_rows():
    side = (SideConstraint([[8e-9]], 0),) * 2
    result = solve([[0]], [1], [1], side=side, upper_factor=1, tol=1e-8, verbose=0)
    assert not result.certified and result.status != "optimal"
    assert result.eta_max == pytest.approx(8e-9 * np.sqrt(2), rel=1e-12)


@pytest.mark.parametrize("upper_factor", [None, 1])
def test_shortcut_certifies_both_marginals(upper_factor):
    a, b = 1.0, 1.0 + 5e-13
    result = solve([[0]], [a], [b], upper_factor=upper_factor, tol=1e-14, verbose=0)
    assert not result.certified and result.status != "optimal"
    assert result.eta_max == pytest.approx((b - a) / (1 + np.hypot(a, b)), rel=1e-12)


@pytest.mark.parametrize("bounds", [{}, {"upper_factor": 2}, {"upper": [[0.1, np.inf], [np.inf, np.inf]]}])
def test_zero_cost(bounds):
    a, b = [0.4, 0.6], [0.5, 0.5]
    result = solve(np.zeros((2, 2)), a, b, verbose=0, **bounds)
    assert result.status == "optimal", result.residuals
    assert result.objective == 0
    assert result.eta_max <= 1e-8
    np.testing.assert_allclose(result.plan.sum(axis=1), a, atol=1e-8, rtol=0)
    np.testing.assert_allclose(result.plan.sum(axis=0), b, atol=1e-8, rtol=0)
    np.testing.assert_array_equal(result.duals["alpha"], [0, 0])


@pytest.mark.parametrize("upper_factor", [None, 2])
def test_zero_cost_side_constraint_uses_worker(upper_factor):
    side = (SideConstraint([[1, 0], [0, 0]], 0.25),)
    result = solve(np.zeros((2, 2)), [0.4, 0.6], [0.5, 0.5], side=side,
                   upper_factor=upper_factor, time_limit=20, verbose=0)
    assert result.status == "optimal", result.residuals
    assert result.objective == 0
    assert result.plan[0, 0] == pytest.approx(0.25, abs=1e-8)
    np.testing.assert_array_equal(result.duals["alpha"], [0, 0])


def test_gpu_scalar_inequality_limit_without_cuda(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    rows = (SideConstraint([[1]], 1),) * 4 + (SideConstraint([[1]], 1, "le"),)
    with pytest.raises(ValueError, match="at most four scalar rows"):
        solve([[1]], [1], [1], side=rows, device="gpu", verbose=0)
