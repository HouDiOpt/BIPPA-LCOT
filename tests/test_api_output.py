import json
import os
import re

import numpy as np
import pytest

from bippa import SideConstraint, solve


TOL = 1e-8


def _plain():
    rng = np.random.default_rng(123)
    return {"cost": 17 * rng.random((64, 64)), "a": np.full(64, 1 / 64),
            "b": np.full(64, 1 / 64)}


def _product(n=64):
    rng = np.random.default_rng(456)
    a = b = np.full(n, 1 / n)
    cost = 4 + 21 * rng.random((n, n))
    coefficients = 3 * (1 - cost / 25) + 0.2 * rng.random((n, n))
    rhs = float(a @ coefficients @ b)
    return {"cost": cost, "a": a, "b": b, "upper_factor": 1.5,
            "side": (SideConstraint(coefficients, rhs, "le"),)}


def _dense():
    rng = np.random.default_rng(789)
    n = 40
    a = b = np.full(n, 1 / n)
    cost = 11 * rng.random((n, n)) - 3
    seed = (1 - np.eye(n)) / (n * (n - 1))
    upper = seed * rng.uniform(1.5, 2.5, size=seed.shape)
    upper[np.arange(n), (np.arange(n) + 1) % n] = np.inf
    coefficients = 5 * rng.random((n, n))
    rhs = float(np.sum(coefficients * seed))
    return {"cost": cost, "a": a, "b": b, "upper": upper,
            "side": (SideConstraint(coefficients, rhs),)}


@pytest.fixture(scope="module", params=[_plain, _product, _dense], ids=["ot", "product", "dense"])
def solved(request):
    problem = request.param()
    return problem, solve(**problem, tol=TOL, time_limit=20, verbose=0)


def _check_duals(problem, result):
    cost, a, b = (problem[key] for key in ("cost", "a", "b"))
    side = problem.get("side", ())
    duals = result.duals
    assert duals is not None
    assert duals["alpha"].shape == a.shape
    assert duals["beta"].shape == b.shape
    assert duals["w"].shape == (len(side),)
    reduced_cost = cost + duals["alpha"][:, None] + duals["beta"][None, :]
    plan = result.plan
    upper = problem.get("upper")
    if "upper_factor" in problem:
        upper = problem["upper_factor"] * a[:, None] * b
    if upper is None:
        upper = np.full_like(cost, np.inf)

    side_errors = []
    threshold = 1e-5 * np.max(np.abs(cost))
    for row, multiplier in zip(side, duals["w"]):
        reduced_cost += multiplier * row.coefficients
        error = np.sum(row.coefficients * plan) - row.rhs
        if row.sense == "le":
            assert multiplier >= -threshold
            assert abs(multiplier * error) <= threshold
            # This fixture makes the inequality active, testing the scale of w.
            assert multiplier > threshold
            error = max(error, 0.0)
        side_errors.append(error)

    margin = 100 * TOL
    # Entries fixed by both bounds admit either sign of the reduced cost.
    np.testing.assert_allclose(plan[upper == 0.0], 0.0, atol=TOL, rtol=0)
    near_zero = (upper > 0) & (plan <= margin)
    near_upper = (upper > 0) & np.isfinite(upper) & (plan >= upper - margin)
    interior = (upper > 0) & ~near_zero & ~near_upper
    assert near_zero.any() and interior.any()
    if np.isfinite(upper).any():
        assert near_upper.any()
    assert np.all(reduced_cost[near_zero] >= -threshold)
    assert np.all(reduced_cost[near_upper] <= threshold)
    # At tolerance TOL an entry may sit slightly inside a bound with a nonzero
    # reduced cost; test complementarity by the product with the bound distance.
    distance = np.minimum(plan, np.where(np.isfinite(upper), upper - plan, np.inf))
    assert np.max(np.abs(reduced_cost[interior]) * distance[interior]) <= 1e-7 * np.max(np.abs(cost))

    marginal_error = np.r_[plan.sum(axis=1) - a, plan.sum(axis=0) - b]
    rhs = [row.rhs for row in side]
    eta_p = max(np.linalg.norm(marginal_error) / (1 + np.linalg.norm(np.r_[a, b])),
                np.linalg.norm(side_errors) / (1 + np.linalg.norm(rhs)))
    if "upper" in problem:
        limits = upper[np.isfinite(upper)]
        excess = np.maximum(plan[np.isfinite(upper)] - limits, 0.0)
        eta_p = max(eta_p, np.linalg.norm(excess) / (1 + np.linalg.norm(limits)),
                    np.linalg.norm(np.minimum(plan, 0.0)) / (1 + np.linalg.norm(plan)))
    assert eta_p == pytest.approx(result.residuals["eta_p"], abs=1e-10, rel=0)


def test_output_and_original_coordinate_duals(solved):
    problem, result = solved
    assert result.status == "optimal"
    assert result.certified
    assert result.version == "1.0.0"
    assert result.wall_time >= result.solve_time > 0
    assert result.info["full_phase"]["iterations"] >= 0
    assert result.info["full_phase"]["seconds"] >= 0
    assert result.info["reduced_phase"]["steps"] >= 0
    assert result.info["reduced_phase"]["seconds"] >= 0
    assert result.info["newton"] >= 0
    assert result.info["cg"] >= 0
    if "free_fraction" in result.info:
        assert 0 <= result.info["free_fraction"] <= 1
    _check_duals(problem, result)


def test_live_log_output_and_file(capsys, tmp_path):
    log_file = tmp_path / "solve.log"
    log_file.write_text("previous run\n", encoding="utf-8")
    result = solve(**_plain(), time_limit=20, verbose=1, log_file=log_file)
    output = capsys.readouterr().out
    assert "BIPPA 1.0.0  Bregman proximal point method with bound identification" in output
    assert "Full phase\n  Iterations" in output
    assert "Reduced phase\n" in output
    assert re.search(r"^\s+1\s+\d\.\d+e[+-]\d+", output, re.MULTILINE)
    assert f"Status: {result.status}" in output
    assert '{"certified":' not in output
    assert log_file.read_text(encoding="utf-8") == output


def test_silent_stdout(capsys):
    solve(**_plain(), time_limit=20, verbose=0)
    assert capsys.readouterr().out == ""


def test_verbose_two_shows_driver_summary(capsys):
    result = solve(**_plain(), time_limit=20, verbose=2)
    output = capsys.readouterr().out
    summary = next(line for line in output.splitlines() if line.startswith('{"certified":'))
    assert json.loads(summary)["certified"] == result.certified
    assert "Timing breakdown (s):" in output


def test_fixed_plan_file_only_and_failure_status(capsys, tmp_path):
    problem = _plain()
    log_file = tmp_path / "fixed.log"
    result = solve(**problem, upper_factor=1, verbose=0, log_file=log_file)
    assert capsys.readouterr().out == ""
    assert result.backend == "fixed-plan" and result.status == "optimal"
    assert result.duals is None
    assert "Status: optimal" in log_file.read_text(encoding="utf-8")
    row = SideConstraint(np.ones_like(problem["cost"]), 0.5, "le")
    result = solve(**problem, side=(row,), upper_factor=1, verbose=0)
    assert result.status == "error" and not result.certified
    assert result.duals is None


@pytest.mark.parametrize("options", [{"verbose": -1}, {"verbose": 1.5}, {"verbose": 3},
                                     {"log_file": 5}, {"log_file": ""}])
def test_log_options_are_validated(options):
    with pytest.raises(ValueError, match=next(iter(options))):
        solve(**_plain(), **options)


def test_short_time_limit():
    result = solve(**_product(400), tol=TOL, time_limit=0.5, verbose=0)
    if result.certified:
        assert result.status == "optimal"
    else:
        assert result.status in {"time_limit", "inaccurate"}


def test_gpu_product_upper_and_side():
    if not os.environ.get("BIPPA_TEST_GPU"):
        pytest.skip("Set BIPPA_TEST_GPU to exercise the GPU worker")
    pytest.importorskip("cupy")
    problem = _product()
    # The first GPU call compiles kernels into an empty cache.
    result = solve(**problem, device="gpu", tol=TOL, time_limit=600, verbose=0)
    assert result.status == "optimal"
    _check_duals(problem, result)


def test_banner_counts_ge_separately(capsys):
    side = (SideConstraint([[1]], 1, "le"), SideConstraint([[1]], 1, "ge"))
    solve([[1]], [1], [1], side=side, upper_factor=1, verbose=1)
    assert "Side constraints: 0 eq, 1 le, 1 ge" in capsys.readouterr().out


def test_worker_timeout_chains_original_exception():
    import subprocess
    import sys

    from bippa.api import _run_worker

    command = [sys.executable, "-c", "import time; time.sleep(5)"]
    with pytest.raises(RuntimeError, match="worker timed out") as error:
        _run_worker(command, 0.1, 0, print)
    assert isinstance(error.value.__cause__, subprocess.TimeoutExpired)
