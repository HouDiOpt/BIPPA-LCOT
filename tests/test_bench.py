"""Small original-model comparisons and command-line coverage."""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from bippa import RowwiseConstraint, solve
from bippa.bench import compare, families, instance, table


@pytest.mark.parametrize("family", ["S2", "S4", "S5", "S6"])
def test_standard_family(family):
    inst = instance(family, 64)
    assert inst["cost"].shape == (len(inst["a"]), len(inst["b"]))
    assert max(inst["cost"].shape) <= 64
    rows = compare(inst, methods=("bippa", "highs", "scipy"), tol=1e-9)
    for row in rows:
        assert row["status"] == "optimal", row
        assert row["max_primal_violation"] <= 1e-8, row
        assert row["wall_time"] >= 0
    bippa, highs, scipy = rows
    assert bippa["solve_time"] >= 0
    assert np.isclose(bippa["objective"], highs["objective"], rtol=1e-6, atol=0), rows
    assert np.isclose(highs["objective"], scipy["objective"], rtol=1e-6, atol=0), rows


@pytest.mark.parametrize("family", ["S2", "S5", "S6"])
def test_pot_skips_caps(family):
    row, = compare(instance(family, 64), methods=("pot",))
    assert row["status"] == "skipped"
    assert "caps" in row["reason"]
    assert row["objective"] is None


@pytest.mark.parametrize("family", ["S1", "S3", "S7"])
def test_paper_size_only_family_rejects_other_sizes(family):
    with pytest.raises(NotImplementedError, match="not supported.*1024, 4096, 16384"):
        instance(family, 64)


@pytest.mark.parametrize("family", ["S1", "S3", "S7"])
def test_frozen_input_at_paper_size(family):
    inputs = os.environ.get("BIPPA_BENCH_INPUTS")
    if not inputs or not Path(inputs).is_dir():
        pytest.skip("Set BIPPA_BENCH_INPUTS to the frozen input archive")
    inst = instance(family, 1024)
    assert inst["cost"].shape[1] <= 1024
    assert inst["side"] or inst.get("upper_factor")
    result = solve(**inst, verbose=0)
    assert result.status == "optimal" and result.certified


def test_rectangular_s1_is_unsupported():
    with pytest.raises(NotImplementedError, match="m=8, n=12 is not supported"):
        instance("s1", 12, m=8)


def test_signed_rowwise_residuals_and_table(capsys):
    a = np.array([0.5, 0.5])
    cost = np.array([[0.0, 1.0], [1.0, 0.0]])
    row = RowwiseConstraint(np.array([[1.0, 0.0], [0.0, 1.0]]), np.zeros((2, 2)),
                            np.array([[0.0, 0.2], [0.2, 0.0]]), "ge")
    rows = compare(dict(cost=cost, a=a, b=a, side=(row,)), methods=("scipy", "pot"))
    assert rows[0]["status"] == "optimal"
    assert rows[0]["objective"] == pytest.approx(0.4)
    assert rows[0]["max_primal_violation"] <= 1e-9
    assert rows[0]["rel_gap_to_best"] == 0
    assert rows[1]["status"] == "skipped"
    table(rows)
    assert "BIPPA solve_time (s)" in capsys.readouterr().out


def test_plain_pot():
    pytest.importorskip("ot")
    a = np.array([0.5, 0.5])
    cost = np.array([[0.0, 1.0], [1.0, 0.0]])
    row, = compare(dict(cost=cost, a=a, b=a), methods=("pot",))
    assert row["status"] == "optimal", row
    assert row["objective"] == pytest.approx(0.0)
    assert row["max_primal_violation"] <= 1e-9


def test_installed_package_without_checkout(monkeypatch, tmp_path):
    # An installed package has no reproduce/ directory next to bippa/.
    pytest.importorskip("ot")
    pytest.importorskip("highspy")
    import importlib

    module = sys.modules["bippa.bench.compare"]  # bippa.bench.compare is also the function name
    monkeypatch.setattr(module, "__file__", str(tmp_path / "bippa" / "bench" / "compare.py"))
    real = importlib.import_module

    def no_checkout(name, *args, **kwargs):
        if name.startswith("reproduce"):
            raise ModuleNotFoundError(f"No module named '{name}'", name=name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(module, "import_module", no_checkout)
    a = np.array([0.5, 0.5])
    cost = np.array([[0.0, 1.0], [1.0, 0.0]])
    rows = compare(dict(cost=cost, a=a, b=a), methods=("pot", "highs"))
    assert [row["status"] for row in rows] == ["optimal", "optimal"], rows
    assert rows[1]["backend"] == "highspy-pdlp"
    for row in rows:
        assert row["objective"] == pytest.approx(0.0, abs=1e-9)


def test_cli():
    command = [sys.executable, "-B", "-m", "bippa.bench", "S4", "16",
               "--methods", "bippa,highs"]
    run = subprocess.run(command, capture_output=True, text=True, check=True)
    assert "bippa" in run.stdout and "highs" in run.stdout
    assert run.stdout.count("optimal") == 2, run.stdout


def test_family_names_and_size_validation():
    assert tuple(families()) == ("S1", "S2", "S3", "S4", "S5", "S6", "S7")
    with pytest.raises(ValueError, match="square|grid"):
        instance("S2", 12)
    with pytest.raises(ValueError, match="divisible"):
        instance("S4", 12)
