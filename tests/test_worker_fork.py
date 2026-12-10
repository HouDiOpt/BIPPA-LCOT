"""Server-side tests for the Linux warm worker."""

import json
import os
import re
import signal
from statistics import median
import sys

import pytest
from scipy.sparse import isspmatrix_csr

from bippa import solve
from bippa import _zygote

import test_api_modeling as modeling
import test_api_output as output


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux fork server")
OPTIONS = {"time_limit": 20, "verbose": 0}


@pytest.fixture
def session(monkeypatch):
    server = _zygote._Session()
    monkeypatch.setattr(_zygote, "_session", server)
    yield
    server.close()


def _array_bits(value):
    return value.shape, value.dtype, value.tobytes()


def _dual_bits(value):
    if isinstance(value, list):
        return [_array_bits(item) for item in value]
    return _array_bits(value)


def _assert_equal(fork, fresh):
    if isspmatrix_csr(fresh.plan):
        assert isspmatrix_csr(fork.plan)
        assert fork.plan.shape == fresh.plan.shape
        for name in ("data", "indices", "indptr"):
            assert _array_bits(getattr(fork.plan, name)) == _array_bits(getattr(fresh.plan, name))
    else:
        assert _array_bits(fork.plan) == _array_bits(fresh.plan)
    assert float(fork.objective).hex() == float(fresh.objective).hex()
    assert float(fork.eta_max).hex() == float(fresh.eta_max).hex()
    assert {name: float(value).hex() for name, value in fork.residuals.items()} == {
        name: float(value).hex() for name, value in fresh.residuals.items()
    }
    assert {name: _dual_bits(value) for name, value in fork.duals.items()} == {
        name: _dual_bits(value) for name, value in fresh.duals.items()
    }
    assert (fork.status, fork.certified) == (fresh.status, fresh.certified)


def _server_state():
    state = _zygote._debug_state()
    assert state is not None, f"Fork server unavailable: {_zygote._session.failure}"
    assert not state["cupy_imported"]
    return state


def test_mixed_sequence(session):
    plain = output._plain()
    cases = [
        (plain, {}, "optimal"),
        (output._product(), {}, "optimal"),
        (output._dense(), {}, "optimal"),
        (modeling._rowwise(1, bounded=False), {}, "optimal"),
        (modeling._ge(), {}, "optimal"),
        (modeling._low_rank(), {}, "optimal"),
        (modeling._problem(mass=3.7), {}, "optimal"),
        (modeling._product(), {"plan_format": "sparse"}, "optimal"),
        # Expire before the dense route's first iteration so elapsed
        # clock jitter cannot select different stopping iterates.
        (output._dense(), {"time_limit": 1e-12}, "time_limit"),
        (plain, {}, "optimal"),
    ]
    state = None
    for problem, options, status in cases:
        kwargs = OPTIONS | options
        warm = solve(**problem, **kwargs, worker="fork")
        current = _server_state()
        if state is None:
            state = current
        assert current == state
        fresh = solve(**problem, **kwargs, worker="fresh")
        assert warm.status == status
        _assert_equal(warm, fresh)


def test_gpu_sequence(session):
    if not os.environ.get("BIPPA_TEST_GPU"):
        pytest.skip("Set BIPPA_TEST_GPU to exercise GPU workers")
    pytest.importorskip("cupy")
    options = OPTIONS | {"time_limit": 600}
    state = None
    for problem in (output._product(), modeling._rowwise(1, bounded=True)):
        warm = solve(**problem, **options, device="gpu", worker="fork")
        current = _server_state()
        if state is None:
            state = current
        assert current == state
        fresh = solve(**problem, **options, device="gpu", worker="fresh")
        assert warm.status == "optimal"
        _assert_equal(warm, fresh)


def test_overhead(session):
    bounded = output._product(128)
    plain = {key: bounded[key] for key in ("cost", "a", "b")}
    overhead = {}
    for worker in ("fork", "fresh"):
        samples = []
        for _ in range(6):
            result = solve(**plain, **OPTIONS, worker=worker)
            assert result.certified
            samples.append(result.wall_time - result.solve_time)
            if worker == "fork":
                _server_state()
        overhead[worker] = median(samples[1:])
    print(f"Median overhead, calls 2–6 (n=128): fork={overhead['fork']:.3f} s, "
          f"fresh={overhead['fresh']:.3f} s")
    assert overhead["fork"] < 0.35


def test_restart_after_sigkill(session):
    problem = output._plain()
    before = solve(**problem, **OPTIONS, worker="auto")
    state = _server_state()
    os.kill(state["pid"], signal.SIGKILL)
    after = solve(**problem, **OPTIONS, worker="fork")
    assert _server_state()["pid"] != state["pid"]
    _assert_equal(after, before)


def _log_content(log):
    """Compare the emitted content, allowing the measured times to differ."""
    content = []
    step_times = False
    for line in log.splitlines():
        if line.startswith('{"certified":'):
            summary = json.loads(line)
            for key in ("total", "p1", "times"):
                summary.pop(key)
            content.append(summary)
        elif line.startswith("Timing breakdown (s):"):
            content.append(re.sub(r"=-?\d+\.\d+", "=<seconds>", line))
        else:
            if line.lstrip().startswith("Step "):
                step_times = line.endswith("Time (s)")
            elif step_times and re.match(r"^\s+\d+\s", line):
                line = re.sub(r"\d+\.\d+$", "<seconds>", line)
            content.append(re.sub(r"\b\d+\.\d{3} s\b", "<seconds>", line))
    return content


@pytest.mark.parametrize("verbose", [0, 1, 2])
def test_log_content(session, verbose, capsys, tmp_path):
    logs = {}
    for worker in ("fork", "fresh"):
        log_file = tmp_path / f"{worker}.log"
        solve(**output._plain(), time_limit=20, verbose=verbose, log_file=log_file, worker=worker)
        if worker == "fork":
            _server_state()
        logs[worker] = log_file.read_text(encoding="utf-8")
        assert capsys.readouterr().out == (logs[worker] if verbose else "")
        assert "Reduced phase\n" in logs[worker]
    assert _log_content(logs["fork"]) == _log_content(logs["fresh"])
