import os

import numpy as np
import pytest

from bippa import SideConstraint, solve
from bippa.compat import emd, emd2
from examples.partial import example_problem, partial_plan


LOG_KEYS = {"cost", "u", "v", "warning", "result_code", "status", "residuals", "w"}


@pytest.fixture(scope="module", params=[(20, 30), (64, 64)])
def problem(request):
    m, n = request.param
    rng = np.random.default_rng(123)
    cost = 1 + rng.random((m, n))
    a = rng.uniform(1, 2, m)
    b = rng.uniform(1, 2, n)
    return a / a.sum(), b / b.sum(), cost


@pytest.fixture(scope="module")
def plan_and_log(problem):
    return emd(*problem, log=True)


def test_pot_objectives(problem, plan_and_log):
    ot = pytest.importorskip("ot")
    a, b, M = problem
    plan, info = plan_and_log
    pot_plan = ot.emd(a, b, M)
    pot_cost = ot.emd2(a, b, M)
    cost, cost_info = emd2(a, b, M, log=True)
    np.testing.assert_allclose(np.sum(plan * M), np.sum(pot_plan * M), rtol=1e-7, atol=0)
    np.testing.assert_allclose([cost, info["cost"]], pot_cost, rtol=1e-7, atol=0)
    assert cost_info.keys() == LOG_KEYS
    assert cost_info["status"] == "optimal"
    assert cost_info["cost"] == cost


def test_numpy_plan_matches_solve_bitwise(problem, plan_and_log):
    a, b, M = problem
    plan, _ = plan_and_log
    reference = solve(M, a, b, verbose=0).plan
    assert type(plan) is np.ndarray
    assert plan.dtype == reference.dtype == np.float64
    assert plan.shape == reference.shape
    assert plan.tobytes() == reference.tobytes()


def test_log_and_dual_signs(problem, plan_and_log):
    a, b, M = problem
    plan, info = plan_and_log
    assert info.keys() == LOG_KEYS
    assert info["status"] == "optimal"
    assert info["warning"] is None
    assert info["result_code"] == 1
    assert {"eta_p", "eta_d", "eta_g"} <= info["residuals"].keys()
    assert info["w"].size == 0
    np.testing.assert_allclose(plan.sum(axis=1), a, rtol=0, atol=1e-7)
    np.testing.assert_allclose(plan.sum(axis=0), b, rtol=0, atol=1e-7)
    reduced = M - info["u"][:, None] - info["v"][None, :]
    assert np.all(reduced >= -1e-7)
    support = plan > 1e-7
    assert support.any()
    np.testing.assert_allclose(reduced[support], 0, rtol=0, atol=1e-7)
    np.testing.assert_allclose(plan * reduced, 0, rtol=0, atol=1e-7)


@pytest.mark.parametrize(("a", "b"), [([], None), (None, [])])
def test_uniform_default(a, b):
    M = np.array([[0, 9, 1, 9], [9, 2, 9, 3]], dtype=np.float32)
    plan = emd(a, b, M)
    expected = np.array([[0.25, 0, 0.25, 0], [0, 0.25, 0, 0.25]])
    assert plan.dtype == np.float64
    np.testing.assert_allclose(plan, expected, rtol=0, atol=1e-8)


def test_fixed_plan_log_and_infeasible_side():
    M = np.array([[0.0, 1.0], [2.0, 0.0]])
    assert emd2(None, None, M, upper_factor=1) == 0.75
    side = (SideConstraint(np.ones_like(M), 0.5, "le"),)
    _, info = emd(None, None, M, upper_factor=1, side=side, log=True)
    assert info.keys() == LOG_KEYS
    assert info["result_code"] == 0
    assert info["status"] == "error"
    assert info["status"] in info["warning"]
    assert info["u"] is info["v"] is info["w"] is None


def test_torch_cpu():
    torch = pytest.importorskip("torch")
    a = torch.tensor([0.375, 0.625], requires_grad=True)
    b = torch.tensor([0.5, 0.5])
    M = torch.tensor([[0.0, 2.0], [1.0, 0.0]], requires_grad=True)
    plan = emd(a, b, M)
    assert isinstance(plan, torch.Tensor)
    assert plan.device == M.device
    assert plan.dtype == torch.float64
    assert not plan.requires_grad
    torch.testing.assert_close(plan.sum(dim=1), a.detach().double(), rtol=0, atol=1e-8)
    torch.testing.assert_close(plan.sum(dim=0), b.double(), rtol=0, atol=1e-8)


def test_jax_cpu_preserves_float64():
    jax = pytest.importorskip("jax")
    cpu = jax.devices("cpu")[0]
    M = jax.device_put(np.array([[0, 2], [1, 0]], dtype=np.float32), cpu)
    original_x64 = jax.config.x64_enabled
    plan = emd([], [], M, upper_factor=1)
    assert isinstance(plan, jax.Array)
    assert plan.devices() == M.devices()
    assert plan.dtype == np.float64
    assert jax.config.x64_enabled == original_x64
    np.testing.assert_array_equal(np.asarray(plan), np.full((2, 2), 0.25))


def test_cupy_gpu_array_backend():
    if not os.environ.get("BIPPA_TEST_GPU"):
        pytest.skip("Set BIPPA_TEST_GPU to exercise CuPy inputs")
    cp = pytest.importorskip("cupy")
    host = np.array([[0.0, 2.0], [1.0, 0.0]], dtype=np.float32)
    a = np.array([0.375, 0.625])
    M = cp.asarray(host)
    plan = emd(cp.asarray(a), [0.5, 0.5], M)
    assert isinstance(plan, cp.ndarray)
    assert plan.dtype == cp.float64
    assert plan.device == M.device
    assert cp.asnumpy(plan).tobytes() == emd(a, [0.5, 0.5], host).tobytes()
    assert emd2(cp.asarray(a), [0.5, 0.5], M) == emd2(a, [0.5, 0.5], host)


def test_partial_example_against_pot():
    ot = pytest.importorskip("ot")
    a, b, M, s = example_problem()
    plan = partial_plan(a, b, M, s)
    pot_plan = ot.partial.partial_wasserstein(a, b, M, m=s)
    np.testing.assert_allclose(np.sum(plan * M), np.sum(pot_plan * M), rtol=1e-6, atol=0)
    np.testing.assert_allclose(plan.sum(), s, rtol=0, atol=1e-7)
    assert np.all(plan.sum(axis=1) <= a + 1e-7)
    assert np.all(plan.sum(axis=0) <= b + 1e-7)


@pytest.mark.parametrize("function", [emd, emd2])
def test_uncertified_without_log_warns(function):
    side = (SideConstraint([[1]], 0),)
    with pytest.warns(RuntimeWarning, match="status 'error'"):
        value = function([1], [1], [[0]], upper_factor=1, side=side)
    if function is emd:
        np.testing.assert_array_equal(value, [[1]])
    else:
        assert type(value) is float and value == 0
