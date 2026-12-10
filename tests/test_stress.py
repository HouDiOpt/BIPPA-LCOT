"""Exercise the stress instances on CPU and selected cases on an opt-in GPU."""

import os

import numpy as np
import pytest

from bippa import RowwiseConstraint, solve
from stress_cases import (
    ALL_CASE_IDS,
    DEFAULT_CASE_IDS,
    GPU_CASE_IDS,
    case_name,
    highs_reference,
    make_case,
)


TOL = 1e-8
# The solver measures normalized residuals. Allow for their normalization
# when checking individual entries in the original coordinates.
PRIMAL_ATOL = 5 * TOL


def _check_primal(problem, plan):
    cost, a, b = (problem[key] for key in ("cost", "a", "b"))
    assert plan.shape == cost.shape
    assert np.isfinite(plan).all()
    row_mass = plan.sum(axis=1)
    np.testing.assert_allclose(row_mass, a, atol=PRIMAL_ATOL, rtol=0)
    np.testing.assert_allclose(plan.sum(axis=0), b, atol=PRIMAL_ATOL, rtol=0)
    assert plan.min() >= -PRIMAL_ATOL
    cap = problem.get("upper_factor")
    if cap is not None:
        upper = cap * np.outer(a, b) / a.sum()
        assert np.max(plan - upper) <= PRIMAL_ATOL
    for row in problem.get("side", ()):
        if isinstance(row, RowwiseConstraint):
            error = plan @ row.V - row_mass[:, None] * row.X - row.rhs
            assert np.max(error) <= PRIMAL_ATOL
        else:
            error = np.sum(row.coefficients * plan) - row.rhs
            if row.sense == "eq":
                error = abs(error)
            scale = np.max(np.abs(row.coefficients))
            assert error <= PRIMAL_ATOL * scale


def _check_case(case_id, device):
    problem = make_case(case_id)
    result = solve(**problem, device=device, tol=TOL, time_limit=120, verbose=1)
    details = (f"{case_name(case_id)} on {device}: status={result.status}, "
               f"certified={result.certified}, eta_max={result.eta_max}, "
               f"objective={result.objective}, residuals={result.residuals}")
    assert result.status == "optimal" and result.certified, details
    assert 0 <= result.eta_max <= TOL, details
    _check_primal(problem, result.plan)
    reference = highs_reference(problem)
    assert result.objective == pytest.approx(reference.fun, rel=1e-6, abs=0), details
    assert result.objective == pytest.approx(
        np.sum(problem["cost"] * result.plan), rel=1e-12, abs=0
    ), details


# Cases with a known open issue, kept as strict xfail so a fix shows up as XPASS.
KNOWN_ISSUES = {}


def _mark_known(case_id, request):
    if case_id in KNOWN_ISSUES:
        request.applymarker(pytest.mark.xfail(strict=True, reason=KNOWN_ISSUES[case_id]))


@pytest.mark.parametrize("case_id", DEFAULT_CASE_IDS, ids=case_name)
def test_stress_default(case_id, request):
    _mark_known(case_id, request)
    _check_case(case_id, "cpu")


@pytest.mark.stress
@pytest.mark.parametrize("case_id", ALL_CASE_IDS, ids=case_name)
def test_stress_full(case_id, request):
    # For compound marker filters, opt in with BIPPA_STRESS=1.
    if os.getenv("BIPPA_STRESS") != "1" and request.config.option.markexpr.strip() != "stress":
        pytest.skip("Select -m stress or set BIPPA_STRESS=1")
    _mark_known(case_id, request)
    _check_case(case_id, "cpu")


@pytest.fixture(scope="module")
def cuda_available():
    if os.getenv("BIPPA_TEST_GPU") != "1":
        pytest.skip("Set BIPPA_TEST_GPU=1 to exercise the GPU worker")
    cupy = pytest.importorskip("cupy")
    if not cupy.cuda.is_available():
        pytest.skip("CUDA is unavailable")


@pytest.mark.gpu
@pytest.mark.parametrize("case_id", GPU_CASE_IDS, ids=case_name)
def test_stress_gpu(case_id, cuda_available):
    _check_case(case_id, "gpu")
