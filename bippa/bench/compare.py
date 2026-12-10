"""Compare plans on the original, unregularized transport model."""

from importlib import import_module
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from bippa import LowRankConstraint, RowwiseConstraint, SideConstraint, solve
from bippa.api import _upper_matrix, _validate_side

METHODS = ("bippa", "pot", "highs", "scipy", "gurobi")


def _lp(cost, a, b, upper, factor, side):
    m, n = cost.shape
    blocks = [
        sparse.kron(sparse.eye(m), np.ones((1, n)), format="csr"),
        sparse.kron(np.ones((1, m)), sparse.eye(n), format="csr"),
    ]
    targets = [a, b]
    senses = [np.ones(m, dtype=bool), np.ones(n, dtype=bool)]
    for row in side:
        if isinstance(row, RowwiseConstraint):
            k = row.V.shape[1]
            if not k:
                continue
            block = sparse.vstack([
                sparse.kron(sparse.eye(m), row.V[:, j][None, :], format="csr")
                - sparse.kron(sparse.diags(row.X[:, j]), np.ones((1, n)), format="csr")
                for j in range(k)
            ], format="csr")
            rhs = row.rhs.T.ravel()
        elif isinstance(row, LowRankConstraint):
            block = sparse.vstack([
                sparse.csr_matrix(np.outer(f, g).reshape(1, -1))
                for f, g in zip(row.F, row.G)
            ], format="csr")
            rhs = row.rhs
        else:
            block = sparse.csr_matrix(row.coefficients.reshape(1, -1))
            rhs = np.array([row.rhs])
        sign = -1 if row.sense == "ge" else 1
        blocks.append(sign * block)
        targets.append(sign * rhs)
        senses.append(np.full(rhs.size, row.sense == "eq"))
    if factor is not None:
        upper = np.outer(a * (factor / a.sum()), b)
    caps = np.full(cost.size, np.inf) if upper is None else upper.ravel()
    return dict(A=sparse.vstack(blocks, format="csr"), rhs=np.concatenate(targets),
                eq=np.concatenate(senses), c=cost.ravel(), ub=caps)


def _scipy_lp(model, tol, limit):
    eq = model["eq"]
    rhs = model["rhs"]
    matrix = model["A"]
    result = linprog(
        model["c"], A_eq=matrix[eq], b_eq=rhs[eq],
        A_ub=matrix[~eq] if (~eq).any() else None,
        b_ub=rhs[~eq] if (~eq).any() else None,
        bounds=np.column_stack((np.zeros_like(model["ub"]), model["ub"])),
        method="highs-ds", options={
            "time_limit": limit, "primal_feasibility_tolerance": tol,
            "dual_feasibility_tolerance": tol,
        },
    )
    status = {0: "optimal", 1: "time_limit", 2: "infeasible", 3: "unbounded"}
    return status.get(result.status, "error"), result.x, str(result.message)


def _native_lp(adapters, method, model, tol, limit):
    with TemporaryDirectory(prefix="bippa-bench-") as temporary:
        if method == "gurobi":
            record = adapters.gurobi(model, "gurobi_ds", tol, limit, Path(temporary), "bench")
        else:
            record = adapters.highs(model, "highs_pdlp", tol, limit, Path(temporary), "bench")
    native = record["native_status"]
    if record["limit_hit"]:
        status = "time_limit"
    elif native in (2, "Optimal"):
        status = "optimal"
    elif native in (3, "Infeasible"):
        status = "infeasible"
    elif native in (5, "Unbounded"):
        status = "unbounded"
    else:
        status = "error"
    vectors = record.get("vectors")
    return status, None if vectors is None else vectors[0], str(native)


def _highs_pdlp(model, method, tol, limit, out, tag):
    """HiGHS PDLP through highspy with the settings of the paper adapter.

    Used by an installed package, which has no reproduce/ source checkout.
    """
    import highspy

    if method != "highs_pdlp":
        raise ValueError(method)
    matrix = model["A"]
    eq = np.asarray(model["eq"], dtype=bool)
    lp = highspy.HighsLp()
    lp.num_col_ = len(model["c"])
    lp.num_row_ = matrix.shape[0]
    lp.col_cost_ = model["c"]
    lp.col_lower_ = np.zeros(len(model["c"]))
    lp.col_upper_ = model["ub"]
    lp.row_lower_ = np.where(eq, model["rhs"], -np.inf).astype(np.float64)
    lp.row_upper_ = np.ascontiguousarray(model["rhs"], dtype=np.float64)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = matrix.indptr
    lp.a_matrix_.index_ = matrix.indices
    lp.a_matrix_.value_ = matrix.data
    highs = highspy.Highs()
    try:
        options = dict(output_flag=False, threads=1, time_limit=float(limit),
                       primal_feasibility_tolerance=tol, dual_feasibility_tolerance=tol,
                       solver="pdlp", pdlp_optimality_tolerance=tol)
        for key, value in options.items():
            if highs.setOptionValue(key, value) != highspy.HighsStatus.kOk:
                raise RuntimeError(f"HiGHS option rejected {key}={value}")
        if highs.passModel(lp) != highspy.HighsStatus.kOk:
            raise RuntimeError("HiGHS passModel failed")
        highs.run()
        status = highs.modelStatusToString(highs.getModelStatus())
        if "memory" in status.lower():
            raise MemoryError("HiGHS memory")
        record = dict(native_status=status, limit_hit="time limit" in status.lower(), vectors=None)
        solution = highs.getSolution()
        if not record["limit_hit"] and solution.value_valid and solution.dual_valid:
            values = np.asarray(solution.col_value, dtype=np.float64)
            if not np.isfinite(values).all():
                raise FloatingPointError("non-finite returned vector")
            record["vectors"] = (values,)
        return record
    finally:
        highs.clear()


def _lp_method(method, cost, a, b, upper, factor, side, tol, limit):
    # The paper adapters take an assembled model. An installed package has
    # no reproduce/ checkout: HiGHS then runs the same PDLP settings through
    # highspy. Use SciPy's dual simplex when highspy is unavailable.
    adapters = None
    backend = method
    if method != "scipy":
        dependency = "gurobipy" if method == "gurobi" else "highspy"
        try:
            module = import_module(dependency)
            adapters = import_module("reproduce.benchmark.adapters")
        except ImportError as error:
            if method == "gurobi":
                return "skipped", None, str(error), None
            if dependency in sys.modules:
                adapters = SimpleNamespace(highs=_highs_pdlp)
                backend = "highspy-pdlp"
    model = _lp(cost, a, b, upper, factor, side)
    if adapters is None:
        return (*_scipy_lp(model, max(tol, 1e-10), limit), "scipy-highs-ds")
    try:
        native_tol = max(tol, 1e-9 if method == "gurobi" else 1e-10)
        result = _native_lp(adapters, method, model, native_tol, limit)
        return (*result, backend)
    except Exception as error:
        if method == "gurobi" and isinstance(error, module.GurobiError):
            status = "skipped" if error.errno in (10009, 10010) else "error"
            return status, None, str(error), method
        raise


# The POT call of reproduce/benchmark/ot/ot_py310.py ("pot" mode).
_POT_WORKER = """
import json, sys, time
from pathlib import Path
import numpy as np
import ot
work = Path(sys.argv[1])
a, b, C = (np.load(work / f'{k}.npy') for k in ('a', 'b', 'C'))
t = time.perf_counter()
G, log = ot.emd(a, b, C, numItermax=int(1e9), log=True, numThreads=1)
sec = time.perf_counter() - t
np.save(work / 'P.npy', G)
(work / 'result.json').write_text(json.dumps(dict(
    seconds=sec, result_code=int(log['result_code']), warning=log.get('warning'))))
"""


def _pot(cost, a, b, upper, factor, side, limit):
    if upper is not None or factor is not None or side:
        return "skipped", None, "POT EMD cannot express caps or side constraints"
    if find_spec("ot") is None:
        return "skipped", None, "POT package (ot) is unavailable"
    worker = Path(__file__).resolve().parents[2] / "reproduce/benchmark/ot/ot_py310.py"
    # Run the existing paper worker with the caller's PYTHONPATH so that
    # optional POT installs are visible. The parent enforces its time limit.
    # An installed package has no reproduce/ checkout; it runs the same call.
    command = ([sys.executable, "-B", str(worker), "pot"] if worker.is_file()
               else [sys.executable, "-B", "-c", _POT_WORKER])
    with TemporaryDirectory(prefix="bippa-pot-") as temporary:
        work = Path(temporary)
        for name, values in (("a", a), ("b", b), ("C", cost)):
            np.save(work / f"{name}.npy", values)
        try:
            run = subprocess.run(
                [*command, str(work)],
                capture_output=True, text=True, timeout=limit, check=False,
            )
        except subprocess.TimeoutExpired:
            return "time_limit", None, "POT worker exceeded its wall-time limit"
        if run.returncode:
            message = run.stderr.strip().splitlines() or ["POT worker failed"]
            status = "skipped" if "ModuleNotFoundError:" in message[-1] else "error"
            return status, None, message[-1]
        log = json.loads((work / "result.json").read_text())
        status = "optimal" if log["result_code"] == 1 else "inaccurate"
        return status, np.load(work / "P.npy"), log.get("warning")


def _max_violation(plan, a, b, upper, factor, side):
    rows = plan.sum(axis=1)
    value = max(0.0, -float(plan.min()), float(np.max(np.abs(rows - a))),
                float(np.max(np.abs(plan.sum(axis=0) - b))))
    if upper is not None or factor is not None:
        for start in range(0, len(a), 128):
            stop = min(start + 128, len(a))
            caps = (upper[start:stop] if upper is not None
                    else np.outer(a[start:stop] * (factor / a.sum()), b))
            value = max(value, float(np.max(plan[start:stop] - caps)))
    for row in side:
        if isinstance(row, RowwiseConstraint):
            error = plan @ row.V - rows[:, None] * row.X - row.rhs
        elif isinstance(row, LowRankConstraint):
            error = np.sum(row.F * (plan @ row.G.T).T, axis=1) - row.rhs
        else:
            error = np.einsum("ij,ij->", plan, row.coefficients) - row.rhs
        excess = {"eq": np.abs, "ge": np.negative, "le": np.asarray}[row.sense](error)
        value = max(value, float(np.max(excess)))
    return value


def compare(inst, methods=METHODS, tol=1e-8, time_limit=600):
    """Return one record per method, with seconds and original-model metrics."""
    names = tuple(method.lower() for method in methods)
    if unknown := set(names).difference(METHODS):
        raise ValueError(f"Unknown method(s): {', '.join(sorted(unknown))}")
    if not np.isfinite(tol) or not 0 < tol < 1:
        raise ValueError("tol must be finite and between zero and one")
    if not np.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("time_limit must be finite and positive")
    cost, a, b = (np.asarray(inst[key], dtype=float) for key in ("cost", "a", "b"))
    if (a.ndim != 1 or b.ndim != 1 or cost.shape != (a.size, b.size)
            or not a.size or not b.size or not np.isfinite(cost).all()
            or not np.isfinite(a).all() or not np.isfinite(b).all()
            or np.any(a <= 0) or np.any(b <= 0)):
        raise ValueError("Expected a finite cost matrix and matching positive marginals")
    mass = a.sum()
    if not np.isfinite(mass) or not np.isclose(b.sum(), mass, rtol=1e-12, atol=0):
        raise ValueError("Marginal masses must be finite and equal")
    side = tuple(_validate_side(row, cost.shape) for row in inst.get("side", ()))
    factor = inst.get("upper_factor")
    upper = inst.get("upper")
    if factor is not None and (upper is not None or not np.isfinite(factor) or factor < 1):
        raise ValueError("upper_factor must be finite and at least one, and supplied without upper")
    if upper is not None:
        upper, _ = _upper_matrix(upper, cost.shape, count=False)

    rows = []
    for method in names:
        start = monotonic()
        record = dict(method=method, status=None, objective=None, rel_gap_to_best=None,
                      max_primal_violation=None, wall_time=None, solve_time=None, reason=None)
        try:
            if method == "bippa":
                result = solve(**inst, tol=tol, time_limit=time_limit, verbose=0)
                status, plan, reason = result.status, result.plan, None
                record["solve_time"] = result.solve_time
            elif method == "pot":
                status, plan, reason = _pot(cost, a, b, upper, factor, side, time_limit)
            else:
                status, plan, reason, backend = _lp_method(
                    method, cost, a, b, upper, factor, side, tol, time_limit,
                )
                record["backend"] = backend
            record.update(status=status, reason=reason)
            if plan is not None:
                if sparse.issparse(plan):
                    plan = plan.toarray()
                plan = np.asarray(plan).reshape(cost.shape)
                if np.isfinite(plan).all():
                    record["objective"] = float(np.einsum("ij,ij->", cost, plan))
                    record["max_primal_violation"] = _max_violation(plan, a, b, upper, factor, side)
                else:
                    record.update(status="error", reason="Solver returned a nonfinite plan")
        except (OSError, ValueError, RuntimeError, MemoryError, OverflowError) as error:
            record.update(status="error", reason=str(error))
        record["wall_time"] = monotonic() - start
        rows.append(record)

    feasible = [row for row in rows if row["max_primal_violation"] is not None
                and row["max_primal_violation"] <= tol and np.isfinite(row["objective"])]
    if feasible:
        best = min(row["objective"] for row in feasible)
        for row in feasible:
            row["rel_gap_to_best"] = (row["objective"] - best) / max(abs(best), 1e-12)
    return rows


def table(rows):
    """Print a plain-text comparison table."""
    keys = ("method", "status", "objective", "rel_gap_to_best", "max_primal_violation",
            "wall_time", "solve_time", "reason")
    header = ("method", "status", "objective", "rel_gap_to_best", "max_primal_violation",
              "wall_time (s)", "BIPPA solve_time (s)", "reason")

    def cell(value):
        if value is None:
            return "-"
        if isinstance(value, float):
            return f"{value:.9g}"
        return " ".join(str(value).split())

    lines = [header, *(tuple(cell(row.get(key)) for key in keys) for row in rows)]
    widths = [max(map(len, column)) for column in zip(*lines)]
    for line in lines:
        print("  ".join(value.ljust(width) for value, width in zip(line, widths)).rstrip())
