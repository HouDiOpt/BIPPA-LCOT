"""Modeling inputs and solver selection for LCOT."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
import json
import math
from numbers import Integral
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Thread
from time import monotonic

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import norm
from scipy.sparse import csr_matrix, issparse, load_npz, spmatrix

from . import _log

VERSION = "1.0.0"
# About 1 GiB of float64 coefficients for families lowered to scalar rows.
_MAX_LOWERED_ENTRIES = 2 ** 27


@dataclass(frozen=True)
class SideConstraint:
    """One linear row with sense 'eq', 'le', or 'ge'.

    Sparse coefficients are converted to a dense matrix for the solver.
    """

    coefficients: ArrayLike | spmatrix
    rhs: float
    sense: str = "eq"


@dataclass(frozen=True)
class RowwiseConstraint:
    """Entrywise constraint on P @ V - diag(P @ 1) @ X, with rhs shaped like X."""

    V: ArrayLike
    X: ArrayLike
    rhs: ArrayLike
    sense: str = "eq"


@dataclass(frozen=True)
class LowRankConstraint:
    """Row l constrains F[l, :] @ P @ G[l, :]."""

    F: ArrayLike
    G: ArrayLike
    rhs: ArrayLike
    sense: str = "eq"


@dataclass(frozen=True)
class Result:
    """Transport plan, objective, residuals, certification flag and backend.

    ``status`` describes termination. ``duals`` contains the original-coordinate
    multipliers alpha, beta and w in input order, using the sign convention
    C + alpha[:, None] + beta[None, :] + sum(w[l] * A_l). The sign of w
    is nonnegative for 'le' and nonpositive for 'ge'. With a constraint
    family, w is a list of arrays shaped like the input right-hand sides.
    Duals are None for a fixed plan. ``solve_time`` is the solver's reported time and ``wall_time``
    includes subprocess overhead, both in seconds. ``info`` gives phase times
    and iteration counts, plus the final free fraction when available.
    ``version`` identifies the package that produced the result.
    """

    plan: NDArray | csr_matrix
    certified: bool
    objective: float
    eta_max: float
    residuals: dict[str, float]
    backend: str = "bippa"
    status: str = "inaccurate"
    duals: dict[str, NDArray | list[NDArray]] | None = None
    solve_time: float = 0.0
    wall_time: float = 0.0
    info: dict = field(default_factory=dict)
    version: str = VERSION


def solve(
    cost: ArrayLike,
    a: ArrayLike,
    b: ArrayLike,
    *,
    side: tuple[SideConstraint | RowwiseConstraint | LowRankConstraint, ...] = (),
    upper_factor: float | None = None,
    upper: ArrayLike | None = None,
    device: str = "cpu",
    tol: float = 1e-8,
    time_limit: float = 3600,
    verbose: int = 1,
    log_file: str | os.PathLike | None = None,
    plan_format: str = "dense",
    worker: str = "auto",
) -> Result:
    """Solve LCOT with positive equal-mass marginals and optional upper bounds.

    Pass `upper` with the same shape as cost. Entries of +inf or [] leave
    those positions uncapped, and `upper=[]` omits all upper bounds.
    General matrices use the dense BIPPA path. Product bounds select the
    original fast path. `upper_factor=kappa` gives kappa * outer(a, b) / a.sum().
    Use `plan_format="sparse"` to return a SciPy CSR matrix.
    Use `worker="fresh"` to start a new interpreter for each solve.
    `"auto"` and `"fork"` use a preloaded fork server on Linux when available.

    Use `verbose=0` for silence or `verbose=2` for additional timing details.
    `log_file` overwrites the given path with at least the level-1 log.
    """
    started = monotonic()
    if device not in {"cpu", "gpu"}:
        raise ValueError("device must be 'cpu' or 'gpu'")
    if plan_format not in ("dense", "sparse"):
        raise ValueError("plan_format must be 'dense' or 'sparse'")
    if worker not in ("auto", "fork", "fresh"):
        raise ValueError("worker must be 'auto', 'fork', or 'fresh'")
    if not math.isfinite(tol) or not 0 < tol < 1:
        raise ValueError("tol must be finite and between zero and one")
    if not math.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("time_limit must be finite and positive")
    if isinstance(verbose, bool) or not isinstance(verbose, Integral) or verbose not in (0, 1, 2):
        raise ValueError("verbose must be 0, 1 or 2")
    if log_file is not None:
        try:
            log_file = os.fspath(log_file)
        except TypeError as exc:
            raise ValueError("log_file must be a string or path-like object") from exc
        if not isinstance(log_file, str) or not log_file or "\x00" in log_file:
            raise ValueError("log_file must be a nonempty path")
    if upper is not None and upper_factor is not None:
        raise ValueError("supply either upper or upper_factor")
    if upper_factor is not None and (not math.isfinite(upper_factor) or upper_factor < 1):
        raise ValueError("upper_factor must be finite and at least one")

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    cost = np.asarray(cost, dtype=np.float64)
    for marginal in (a, b):
        if (marginal.ndim != 1 or not marginal.size or not np.isfinite(marginal).all()
                or (marginal <= 0).any()):
            raise ValueError("each marginal must be a positive finite vector")
    with np.errstate(over="ignore"):
        mass, b_mass = float(a.sum()), float(b.sum())
    if not (math.isfinite(mass) and math.isfinite(b_mass)
            and abs(mass - b_mass) <= 1e-12 * mass):
        raise ValueError("marginals must have equal finite total mass to relative tolerance 1e-12")
    if cost.shape != (a.size, b.size) or not np.isfinite(cost).all():
        raise ValueError("cost must be a finite matrix of shape (len(a), len(b))")

    side = tuple(_validate_side(row, cost.shape) for row in side)
    grouped_duals = any(not isinstance(row, SideConstraint) for row in side)
    scaled_a, scaled_b = (a, b) if mass == 1 else (a / mass, b / mass)
    if (scaled_a == 0).any() or (scaled_b == 0).any():
        raise ValueError("normalizing the marginals underflows a positive entry")

    dense_upper = None
    finite_bounds = 0
    log_level = max(int(verbose), int(log_file is not None))
    if upper is not None:
        upper, finite_bounds = _upper_matrix(upper, cost.shape, count=bool(log_level))
        if upper is not None:
            scaled_upper = upper if mass == 1 else upper / mass
            upper_factor = _product_factor(scaled_upper, scaled_a, scaled_b)
            if upper_factor is None:
                dense_upper = scaled_upper
    if dense_upper is not None and grouped_duals:
        raise ValueError("general upper bounds support only plain SideConstraint rows")
    native_rowwise = (len(side) == 1 and isinstance(side[0], RowwiseConstraint)
                      and side[0].rhs.shape[1] == 1)
    # Families other than a sole k=1 rowwise block become scalar rank-one
    # rows, and the full phase forms each as an m x n coefficient matrix.
    lowered = sum(np.size(row.rhs) for row in side
                  if not isinstance(row, SideConstraint) and not native_rowwise)
    if lowered * cost.size > _MAX_LOWERED_ENTRIES:
        raise ValueError(
            f"constraint families expand to {lowered} scalar rows of size {cost.shape[0]} x "
            f"{cost.shape[1]}, above the limit of {_MAX_LOWERED_ENTRIES:.3g} coefficient entries; "
            "use a single RowwiseConstraint with k=1 or fewer rows")
    # The unbounded GPU full phase supports inequality slack roots
    # for at most four scalar rows. Its native rowwise root has no such cap.
    if (device == "gpu" and upper_factor is None and dense_upper is None
            and not native_rowwise and any(row.sense != "eq" for row in side)
            and sum(np.size(row.rhs) for row in side) > 4):
        raise ValueError("unbounded GPU problems with inequalities require at most four scalar rows")

    destination = open(log_file, "w", encoding="utf-8") if log_file is not None else nullcontext()
    with destination as log:
        def emit(line):
            if verbose:
                print(line, file=sys.stdout, flush=True)
            if log is not None:
                print(line, file=log, flush=True)

        if log_level:
            row_counts = [sum(np.size(row.rhs) for row in side if row.sense == sense)
                          for sense in ("eq", "le", "ge")]
            for line in _log.banner(VERSION, cost.shape, *row_counts, upper_factor,
                                    finite_bounds if dense_upper is not None else None,
                                    device, tol, time_limit):
                emit(line)
        fixed_plan = upper_factor == 1.0
        constant_cost = not fixed_plan and cost.min() == cost.max()
        outer_is_optimal = constant_cost and not side and dense_upper is None
        if fixed_plan or outer_is_optimal:
            shortcut_started = monotonic()
            plan = np.outer(scaled_a, scaled_b)
            if plan_format == "sparse":
                plan = csr_matrix(plan)
            if mass != 1:
                plan = plan * mass
            duals = {"alpha": -cost.max(axis=1), "beta": np.zeros_like(b), "w": np.empty(0)}
            if fixed_plan:
                # All capacities are used. Nonpositive raw costs and their
                # bound multipliers give a dual witness with zero side duals.
                certificate = _dual_certificate(cost, plan, a, b, (), upper, upper_factor, mass, duals)
                backend = "fixed-plan"
            else:
                pobj = _objective(cost, plan)
                certificate = {"pobj": pobj, "eta_d": 0.0,
                               "eta_g": _relative_gap(pobj, float(cost[0, 0]) * mass)}
                backend = "constant-cost"
            report = {"internal": certificate, "certified": True, "total_seconds": monotonic() - shortcut_started,
                      "duals": None if fixed_plan else duals}
        else:
            worker_cost = cost
            if constant_cost:
                # A separable cost is constant on the equality marginals.
                # Distinct rows and columns also avoid collapsing the problem
                # to a single row or column in the solver's aggregation step.
                row_cost = 1.0 + np.arange(a.size) / a.size
                col_cost = np.arange(b.size) / b.size
                worker_cost = row_cost[:, None] + col_cost
            # A mass-dependent residual can increase by up to max(1, mass).
            worker_tol = max(math.ulp(0.0), tol / max(1.0, mass))
            plan, report = _solve_worker(
                worker_cost, scaled_a, scaled_b, side, dense_upper, upper_factor,
                device, worker_tol, time_limit, log_level, emit, mass, plan_format, worker,
            )
            if mass != 1:
                plan = plan * mass
            duals = report["duals"]
            if constant_cost:
                # An exact dual for the original constant objective.
                duals["alpha"].fill(-cost[0, 0])
                duals["beta"].fill(0.0)
                duals["w"].fill(0.0)
            _restore_side_duals(duals, side, grouped_duals)
            certificate = _dual_certificate(cost, plan, a, b, side, upper, upper_factor, mass, duals)
            report["internal"] = certificate
            backend = "bippa-dense" if dense_upper is not None else "bippa"
        certificate["eta_p"] = _primal_violation(plan, a, b, side, upper, upper_factor, mass)
        result = _result(plan, report, tol, backend, monotonic() - started)
        if log_level == 2:
            emit(_log.timing(report))
        if log_level:
            for line in _log.summary(result):
                emit(line)
    return result


def _validate_side(row, shape):
    if not isinstance(row, (SideConstraint, RowwiseConstraint, LowRankConstraint)):
        raise ValueError("side must contain SideConstraint, RowwiseConstraint or LowRankConstraint objects")
    if row.sense not in ("eq", "le", "ge"):
        raise ValueError("side rows must specify 'eq', 'le' or 'ge'")
    rhs = np.asarray(row.rhs, dtype=np.float64)
    if not rhs.size or not np.isfinite(rhs).all():
        raise ValueError("side rows must have a nonempty finite rhs")

    m, n = shape
    if isinstance(row, SideConstraint):
        coefficients = row.coefficients
        # The frozen drivers accept dense scalar rows, but reject kind 'sparse'.
        if issparse(coefficients):
            coefficients = coefficients.astype(np.float64).toarray()
        coefficients = np.asarray(coefficients, dtype=np.float64)
        if coefficients.shape != shape or not np.isfinite(coefficients).all():
            raise ValueError("each side coefficient matrix must be finite and match cost")
        if rhs.ndim != 0:
            raise ValueError("SideConstraint requires a scalar rhs")
        return SideConstraint(coefficients, float(rhs), row.sense)
    if isinstance(row, RowwiseConstraint):
        V, X = (np.asarray(value, dtype=np.float64) for value in (row.V, row.X))
        if (V.ndim != 2 or V.shape[0] != n or X.shape != (m, V.shape[1])
                or rhs.shape != X.shape or not np.isfinite(V).all() or not np.isfinite(X).all()):
            raise ValueError("RowwiseConstraint requires finite V (n, k), X (m, k) and rhs (m, k)")
        return RowwiseConstraint(V, X, rhs, row.sense)
    F, G = (np.asarray(value, dtype=np.float64) for value in (row.F, row.G))
    if (rhs.ndim != 1 or F.shape != (rhs.size, m) or G.shape != (rhs.size, n)
            or not np.isfinite(F).all() or not np.isfinite(G).all()):
        raise ValueError("LowRankConstraint requires finite F (r, m), G (r, n) and rhs (r,)")
    return LowRankConstraint(F, G, rhs, row.sense)


def _restore_side_duals(duals, side, grouped):
    values = duals["w"]
    groups = []
    start = 0
    for row in side:
        rhs = np.asarray(row.rhs)
        end = start + rhs.size
        if row.sense == "ge":
            values[start:end] *= -1
        groups.append(values[start:end].reshape(rhs.shape))
        start = end
    if grouped:
        duals["w"] = groups


def _relative_gap(pobj, dobj):
    if not (math.isfinite(pobj) and math.isfinite(dobj)):
        return math.inf
    scale = max(1.0, abs(pobj), abs(dobj))
    return (abs(pobj / scale - dobj / scale)
            / (1 / scale + abs(pobj / scale) + abs(dobj / scale)))


def _primal_violation(plan, a, b, side, upper, upper_factor, mass):
    sparse = issparse(plan)
    data = plan.data if sparse else plan.ravel()
    if not np.isfinite(data).all():
        return math.inf
    rows, cols = (np.asarray(plan.sum(axis)).ravel() for axis in (1, 0))
    marginal_error = np.r_[rows - a, cols - b]
    if not np.isfinite(marginal_error).all():
        return math.inf
    marginal = norm(marginal_error) / (1 + norm(np.r_[a, b]))
    lower = norm(np.minimum(data, 0)) / (1 + norm(data))
    errors, targets = [], []
    for row in side:
        if isinstance(row, RowwiseConstraint):
            value = plan @ row.V - rows[:, None] * row.X
        elif isinstance(row, LowRankConstraint):
            value = np.sum(row.F * (plan @ row.G.T).T, axis=1)
        elif sparse:
            value = plan.multiply(row.coefficients).sum()
        else:
            value = np.sum(plan * row.coefficients)
        error = value - row.rhs
        if not np.isfinite(error).all():
            return math.inf
        if row.sense != "eq":
            error = np.maximum(-error if row.sense == "ge" else error, 0)
        errors.append(np.ravel(error))
        targets.append(np.ravel(row.rhs))
    side_error = norm(np.concatenate(errors)) / (1 + norm(np.concatenate(targets))) if side else 0.0

    excess_norm = upper_norm = 0.0
    if upper is not None or upper_factor is not None:
        # Bound working memory even when certifying a sparse product plan.
        if upper is None:
            normalized_b = b / mass
            weighted_a = (a / mass) * upper_factor
            upper_norm = (norm(weighted_a) * norm(normalized_b)) * mass
        for start in range(0, a.size, 128):
            stop = min(start + 128, a.size)
            block = plan[start:stop]
            if upper is not None:
                limits = upper[start:stop]
                upper_norm = math.hypot(upper_norm, norm(limits[np.isfinite(limits)]))
            if sparse:
                entries = block.tocoo()
                values = entries.data
                caps = (limits[entries.row, entries.col] if upper is not None
                        else (weighted_a[start + entries.row] * normalized_b[entries.col]) * mass)
            else:
                values = block
                caps = (limits if upper is not None
                        else (weighted_a[start:stop, None] * normalized_b) * mass)
            excess_norm = math.hypot(excess_norm, norm(np.maximum(values - caps, 0).ravel()))
    return max(marginal, side_error, lower, excess_norm / (1 + upper_norm))


def _objective(cost, plan):
    if issparse(plan):
        entries = plan.tocoo()
        return float(entries.data @ cost[entries.row, entries.col])
    return float(np.einsum("ij,ij->", cost, plan))


def _dual_certificate(cost, plan, a, b, side, upper, upper_factor, mass, duals):
    alpha, beta, w = (duals[name] for name in ("alpha", "beta", "w"))
    dobj = -float(a @ alpha + b @ beta)
    sign_error = 0.0
    for row, dual in zip(side, w):
        dobj -= float(np.ravel(row.rhs) @ np.ravel(dual))
        if row.sense != "eq":
            wrong_sign = np.asarray(dual) if row.sense == "ge" else -np.asarray(dual)
            sign_error = math.hypot(sign_error, norm(np.maximum(wrong_sign, 0), check_finite=False))

    # At a finite upper bound choose Theta = max(-raw, 0). This makes
    # both Theta and the corresponding lower-bound dual nonnegative.
    cost_norm = transport_error = bound_cost = 0.0
    if upper is None and upper_factor is not None:
        weighted_a = (a / mass) * upper_factor
        normalized_b = b / mass
    for start in range(0, a.size, 128):
        block = slice(start, start + 128)
        cost_block = cost[block]
        raw = cost_block + alpha[block, None] + beta
        for row, dual in zip(side, w):
            if isinstance(row, RowwiseConstraint):
                multipliers = dual[block]
                raw += multipliers @ row.V.T - np.sum(multipliers * row.X[block], axis=1)[:, None]
            elif isinstance(row, LowRankConstraint):
                raw += (row.F[:, block].T * dual) @ row.G
            else:
                raw += dual * row.coefficients[block]
        if not np.isfinite(raw).all():
            return {"pobj": _objective(cost, plan), "eta_d": math.inf, "eta_g": math.inf}
        negative = np.maximum(-raw, 0)
        if upper is not None:
            limits = upper[block]
            finite = np.isfinite(limits)
            bound_cost += float(limits[finite] @ negative[finite])
            negative[finite] = 0
        elif upper_factor is not None:
            limits = (weighted_a[block, None] * normalized_b) * mass
            bound_cost += float(np.einsum("ij,ij->", limits, negative))
            negative.fill(0)
        cost_norm = math.hypot(cost_norm, norm(cost_block.ravel(), check_finite=False))
        transport_error = math.hypot(transport_error, norm(negative.ravel(), check_finite=False))

    pobj = _objective(cost, plan)
    eta_d = max(transport_error, sign_error) / (1 + cost_norm)
    return {"pobj": pobj, "eta_d": eta_d, "eta_g": _relative_gap(pobj, dobj - bound_cost)}


def _solve_worker(cost, a, b, side, dense_upper, upper_factor, device, tol, time_limit,
                  log_level, emit, mass, plan_format, worker):
    arrays = {"a": a, "b": b, "C": cost}
    if dense_upper is not None:
        arrays["upper"] = dense_upper
    rows = []
    for index, row in enumerate(side):
        key = f"row{index}"
        if isinstance(row, RowwiseConstraint):
            kind = "rowwise"
            arrays[key + "_V"], arrays[key + "_X"] = row.V, row.X
        elif isinstance(row, LowRankConstraint):
            kind = "factored"
            arrays[key + "_F"], arrays[key + "_G"] = row.F, row.G
        else:
            kind = "dense"
            arrays[key] = row.coefficients
        rhs = np.asarray(row.rhs)
        arrays[key + "_rhs"] = rhs if mass == 1 else rhs / mass
        if not np.isfinite(arrays[key + "_rhs"]).all():
            raise ValueError("normalizing the side right-hand side produces a nonfinite value")
        rows.append({"key": key, "kind": kind, "sense": row.sense})

    with TemporaryDirectory(prefix="bippa-") as temporary:
        root = Path(temporary)
        np.savez(root / "input.npz", **arrays)
        settings = {
            "rows": rows, "upper_factor": float(upper_factor or 0.0), "device": device,
            "tol": float(tol), "time_limit": float(time_limit), "log_level": log_level,
            "plan_format": plan_format,
        }
        (root / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
        script = Path(__file__).with_name("_worker.py")
        command = [sys.executable, str(script), str(root)]
        _run_worker(command, time_limit + 180, log_level, emit, worker=worker)
        if plan_format == "sparse":
            plan = load_npz(root / "plan.npz")
        else:
            plan = np.load(root / "plan.npy", allow_pickle=False)
        report = json.loads((root / "run/result.json").read_text(encoding="utf-8"))
        with np.load(root / "duals.npz", allow_pickle=False) as duals:
            report["duals"] = {key: duals[key] for key in ("alpha", "beta", "w")}
    return plan, report


def _start_worker(command, stdout, timeout, worker):
    if worker != "fresh" and sys.platform == "linux":
        from . import _zygote

        job = _zygote.start_job(Path(command[-1]).absolute(), stdout, timeout)
        if job is not None:
            return job
    return subprocess.Popen(
        command, stdout=stdout, stderr=subprocess.PIPE, text=True, errors="replace",
    )


def _run_worker(command, timeout, log_level, emit, *, worker="fresh"):
    # Drain stderr during the solve. Driver stdout is captured separately at level 2.
    capture = (TemporaryFile(mode="w+t", encoding="utf-8", errors="replace")
               if log_level == 2 else nullcontext(subprocess.DEVNULL))
    with capture as stdout, _start_worker(command, stdout, timeout, worker) as proc:
        deadline = monotonic() + timeout
        events = Queue()

        def read_stderr():
            try:
                for line in proc.stderr:
                    events.put(line)
            finally:
                events.put(None)

        reader = Thread(target=read_stderr, daemon=True)
        reader.start()
        stderr = []
        try:
            while True:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout)
                try:
                    line = events.get(timeout=remaining)
                except Empty as exc:
                    raise subprocess.TimeoutExpired(command, timeout) from exc
                if line is None:
                    break
                if line.startswith(_log.PREFIX):
                    emit(line[len(_log.PREFIX):].rstrip("\n"))
                else:
                    stderr.append(line)
            proc.wait(timeout=max(0, deadline - monotonic()))
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"BIPPA worker timed out after {timeout:g} s") from exc
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            reader.join()
        if proc.returncode:
            message = "".join(stderr)[-4000:]
            raise RuntimeError(f"BIPPA worker failed ({proc.returncode}):\n{message}")
        if log_level == 2:
            stdout.seek(0)
            for line in reversed(stdout.read().splitlines()):
                if line.startswith('{"certified":'):
                    emit(line)
                    break


def _upper_matrix(upper: ArrayLike, shape: tuple[int, int], *, count: bool) -> tuple[NDArray | None, int]:
    message = "upper must be a nonnegative matrix with the same shape as cost"
    try:
        bounds = np.asarray(upper, dtype=np.float64)
    except (TypeError, ValueError):
        bounds = None
    if bounds is not None and bounds.shape in {(0,), (0, 0)}:
        return None, 0
    if bounds is None or bounds.shape != shape:
        # Convert empty cells only after the ordinary numeric input path.
        try:
            bounds = np.asarray([
                [np.inf if isinstance(value, list) and not value else value
                 for value in row]
                for row in upper
            ], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(message) from exc
    if bounds.shape != shape or np.isnan(bounds).any() or (bounds < 0).any():
        raise ValueError(message)
    uncapped = np.isposinf(bounds)
    if count:
        # Count from the existing infinity mask in place of its all-reduction.
        finite = bounds.size - np.count_nonzero(uncapped)
        return (bounds if finite else None), finite
    return (None if uncapped.all() else bounds), 0


def _product_factor(upper: NDArray, a: NDArray, b: NDArray) -> float | None:
    """Detect product form up to floating-point roundoff."""
    if not np.isfinite(upper).all() or not (upper > 0).all():
        return None
    i, j = a.argmax(), b.argmax()
    candidate = float(upper[i, j] / (a[i] * b[j]))
    if not math.isfinite(candidate):
        return None
    candidate = max(candidate, 1.0)
    with np.errstate(over="ignore", under="ignore"):
        product = (candidate * a[:, None]) * b
    if np.allclose(upper, product, rtol=4 * np.finfo(np.float64).eps, atol=0):
        return candidate
    return None


def _result(plan: NDArray, report: dict, tol: float, backend: str, wall_time: float) -> Result:
    certificate = report["internal"]
    residuals = {name: certificate[name] for name in ("eta_p", "eta_d", "eta_g")}
    error_terms = residuals.values()
    eta_max = max(error_terms) if all(map(math.isfinite, error_terms)) else math.inf
    certified = bool(report["certified"]) and math.isfinite(certificate["pobj"]) and eta_max <= tol
    status = "inaccurate"
    if certified:
        status = "optimal"
    elif backend == "fixed-plan":
        status = "error"
    elif report.get("deadline_stop"):
        status = "time_limit"
    full, stage = report.get("phase1", {}), report.get("stage", {})
    info = {
        "full_phase": {"iterations": full.get("iterations", 0), "seconds": full.get("seconds", 0.0)},
        "reduced_phase": {"steps": stage.get("steps", 0), "seconds": report.get("stage_seconds", 0.0)},
        "newton": report.get("newton", 0),
        "cg": report.get("pcg", 0),
    }
    if "free_fraction" in report:
        info["free_fraction"] = report["free_fraction"]
    return Result(
        plan=plan,
        certified=certified,
        objective=certificate["pobj"],
        eta_max=eta_max,
        residuals=residuals,
        backend=backend,
        status=status,
        duals=report.get("duals"),
        solve_time=report["total_seconds"],
        wall_time=wall_time,
        info=info,
    )
