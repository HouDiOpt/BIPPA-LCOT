"""Process-local adapter around the unmodified frozen solver drivers."""
import importlib
import json
import os
from pathlib import Path
import runpy
import sys

import _log


# Largest m * n for which plain OT keeps the full graph at the handoff. Up to
# this size the full graph costs no measurable time.
SMALL_PLAIN_OT_ENTRIES = 90_000

def _emit(line):
    print(_log.PREFIX + line, file=sys.stderr, flush=True)


class StepLog(list):
    """Preserve the engine trace while forwarding each completed step."""

    columns = None

    def append(self, row):
        super().append(row)
        if self.columns is None:
            # Fix the table layout from the first step the engine reports.
            self.columns = _log.columns(row)
            _emit(_log.step_header(self.columns))
        _emit(_log.step(row, self.columns))


def _phase_reason(reason):
    # The frozen full phase leaves reason unset when its deadline loop expires.
    if reason is None:
        return "deadline"
    if reason == "stop -> best armed point":
        return "deadline -> best armed point"
    return reason


def _full_done(phase, reduced=True):
    _emit(_log.full_summary(dict(phase, reason=_phase_reason(phase.get("reason")))))
    if reduced:
        _emit(_log.REDUCED_HEADER)


def _install_progress(engine):
    run = engine.run
    trace = None

    def run_with_progress(fs, tol, deadline, log):
        nonlocal trace
        if trace is None:
            # The full phase has no shared trace across the fused and
            # portable routes. Read its completed driver summary at handoff.
            _full_done(sys._getframe(1).f_globals["phase1"])
            trace = StepLog(log)
        start = len(trace)
        answer = run(fs, tol, deadline, trace)
        # The driver retains this list and may pass it back on a continuation.
        log.extend(trace[start:])
        return answer

    engine.run = run_with_progress


def _deadline_stop(report, state, bounded):
    stage = report["stage"]
    # The reduced loop reports 'deadline' explicitly. A full-phase deadline
    # can also exhaust the budget before the first reduced step. For the
    # unbounded duplicate path, use its recorded charged time to recognize
    # the deadline check between original-instance certification attempts.
    if stage.get("stop") == "deadline" or any(
        retry.get("stop") == "deadline" for retry in stage.get("dup_rechecks", ())
    ):
        return True
    if _phase_reason(report["phase1"].get("reason")).startswith("deadline"):
        return True
    return (not bounded and state["red"] is not None and not state["ok"]
            and state["rc"] < state["DUP_RECHECKS"]
            and state["total"] - state["pre_s"] > state["args"].cap)


def _driver_rows(specs, data, a, general_upper):
    import numpy as np
    from lcot_bench.model import Cost, Rows

    def cost_row(kind, coefficients, rhs, sense):
        return Rows("cost", {"cost": vars(Cost(kind, coefficients))}, rhs, sense)

    rows = []
    shift = None
    for spec in specs:
        key, kind, sense = (spec[name] for name in ("key", "kind", "sense"))
        rhs = data[key + "_rhs"]
        flipped = sense == "ge"
        if flipped:
            rhs, sense = -rhs, "le"
        if kind == "dense":
            coefficients = data[key]
            if flipped:
                coefficients = -coefficients
            if general_upper:
                rows.append(Rows("dense", {"M": coefficients[None, :, :]}, rhs.reshape(1), sense))
            else:
                rows.append(cost_row("dense", {"C": coefficients}, rhs.reshape(1), sense))
        elif kind == "factored":
            # Both reduced drivers reject kind 'factored'. A scalar
            # outer cost encodes each identical row F[l, :] @ P @ G[l, :].
            F, G = data[key + "_F"], data[key + "_G"]
            if flipped:
                F = -F
            for f, g, target in zip(F, G, rhs):
                rows.append(cost_row("outer", {"f": f, "g": g}, np.array([target]), sense))
        else:
            V, X = data[key + "_V"], data[key + "_X"]
            if flipped:
                V, X = -V, -X
            if len(specs) == 1 and rhs.shape[1] == 1:
                # Phase I requires X=0. On P @ 1 = a, shifting the RHS
                # removes X; add X*w back to alpha on export.
                shift = X[:, 0]
                shifted_rhs = rhs.ravel(order="C") + a * shift
                rows.append(Rows("rowwise", {"V": V, "X": np.zeros_like(X)}, shifted_rhs, sense))
            else:
                # Both drivers allow one rowwise block with k=1
                # and Phase I cannot mix it with scalar rows. Lower in
                # C order to scalar rank-one rows e_i (V[:, t] - X[i,t])^T.
                f = np.zeros_like(a)
                for i, t in np.ndindex(rhs.shape):
                    f[i] = 1
                    rows.append(cost_row("outer", {"f": f.copy(), "g": V[:, t] - X[i, t]},
                                         np.array([rhs[i, t]]), sense))
                    f[i] = 0
    return rows, shift


def _packed_csr(point, a, b):
    import numpy as np
    from scipy.sparse import csr_matrix

    bits = point["bits"]
    free_i, free_j = np.divmod(point["keys"], b.size)
    # Free values override the saturation mask, including exact zeros.
    np.bitwise_and.at(bits, (free_i, free_j // 8), ~(np.uint8(1) << (free_j % 8).astype(np.uint8)))
    row_indices, col_indices, values = [free_i], [free_j], [point["values"]]
    weighted_a = float(point["capacity"]) * a
    for start in range(0, a.size, 128):
        mask = np.unpackbits(bits[start:start + 128], axis=1, count=b.size, bitorder="little")
        i, j = np.nonzero(mask)
        i += start
        row_indices.append(i)
        col_indices.append(j)
        values.append(weighted_a[i] * b[j])
    plan = csr_matrix((np.concatenate(values), (np.concatenate(row_indices), np.concatenate(col_indices))),
                      shape=(a.size, b.size))
    plan.eliminate_zeros()
    return plan


def _save_plan(root, plan, sparse_output):
    import numpy as np
    from scipy.sparse import csr_matrix, save_npz

    if sparse_output:
        save_npz(root / "plan.npz", csr_matrix(plan), compressed=False)
    else:
        np.save(root / "plan.npy", plan, allow_pickle=False)


_frozen = None


def initialize() -> Path:
    global _frozen
    if _frozen is not None:
        return _frozen
    frozen = Path(__file__).with_name("_frozen")
    sys.path.insert(0, str(frozen))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    import bootstrap  # noqa: F401  # sets up the frozen module paths and schema
    _frozen = frozen
    return frozen


def main(root: Path) -> None:
    frozen = initialize()
    import numpy as np
    from lcot_bench.model import Cost, Instance, dense, save
    from scipy.sparse import csr_matrix

    settings = json.loads((root / "settings.json").read_text(encoding="utf-8"))
    logging = bool(settings["log_level"])
    sparse_output = settings["plan_format"] == "sparse"
    with np.load(root / "input.npz", allow_pickle=False) as data:
        a, b = data["a"], data["b"]
        general_upper = "upper" in data.files
        rows, shift = _driver_rows(settings["rows"], data, a, general_upper)
        problem = Instance(
            a, b, Cost("dense", {"C": data["C"]}),
            rows=rows,
            cap_product=settings["upper_factor"],
        )
        if general_upper:
            from _dense_upper import solve

            if logging:
                _emit(_log.FULL_HEADER)
            plan, duals, report = solve(
                problem, data["upper"], settings["tol"], settings["time_limit"], settings["device"],
                log=StepLog() if logging else [], phase_done=_full_done if logging else None,
            )
            output = root / "run"
            output.mkdir()
            _save_plan(root, plan, sparse_output)
            np.savez(root / "duals.npz", **duals)
            (output / "result.json").write_text(json.dumps(report), encoding="utf-8")
            return

    input_dir, output_dir = root / "instance", root / "run"
    save(problem, input_dir)
    bounded = bool(problem.cap_product)
    driver = frozen / ("run_cap.py" if bounded else "lcot2d.py")
    engine = importlib.import_module("engine_cap" if bounded else "engine_unbounded")
    if not bounded and not problem.rows and problem.shape[0] * problem.shape[1] <= SMALL_PLAIN_OT_ENTRIES:
        # The reduced-phase screen keeps too few entries on some small plain OT
        # problems, so the retained graph cannot carry the marginals. Keep every
        # entry at the handoff (DELTA only enters the handoff mask).
        engine.DELTA = 0.0
    if min(problem.shape) < engine.FEAS:
        # Use portable screening when the top-k kernel needs more columns
        # than the matrix has.
        engine.SCREEN_FAST = False
        engine.SEED = min(engine.SEED, b.size)
        engine.WIT = min(engine.WIT, b.size)
        if not bounded:
            engine.PRICE_ROW = min(engine.PRICE_ROW, b.size)

    sys.argv = [
        str(driver), str(frozen), str(input_dir), settings["device"], str(output_dir),
        "--tol", str(settings["tol"]), "--cap", str(settings["time_limit"]),
    ]
    if bounded:
        sys.argv.append("--no-audit")  # portable API uses the driver's internal certificate
    if logging:
        _install_progress(engine)
        _emit(_log.FULL_HEADER)
    state = runpy.run_path(str(driver), run_name="__main__")
    # Both export formats restore the engine's cost scale. The frozen
    # duplicate routes also expand the multipliers before exporting the point.
    if not bounded:
        point = state["pt"]
        plan = point["P"]
        if settings["device"] == "gpu":
            import cupy as cp
            from cupyx.scipy import sparse as cuda_sparse

            if isinstance(plan, cp.ndarray):
                plan = cp.asnumpy(plan)
            elif isinstance(plan, cuda_sparse.spmatrix):
                plan = plan.get()
        if not sparse_output:
            plan = dense(plan)
        duals = {key: engine._h(point[key]) for key in ("alpha", "beta")}
        side_duals = point["w"]
    else:
        with np.load(output_dir / "point.npz", allow_pickle=False) as point:
            kind = point["kind"].item()
            if kind == "dense":
                plan = point["P"]
            elif kind == "csr":
                plan = csr_matrix(
                    (point["data"], point["indices"], point["indptr"]),
                    shape=tuple(point["shape"]),
                )
                if not sparse_output:
                    plan = plan.toarray()
            elif kind == "packed":
                if sparse_output:
                    plan = _packed_csr(point, a, b)
                else:
                    upper = float(point["capacity"]) * a[:, None] * b
                    mask = np.unpackbits(point["bits"], axis=1, count=b.size, bitorder="little")
                    plan = np.where(mask, upper, 0.0)
                    plan.ravel()[point["keys"]] = point["values"]
            else:
                raise ValueError(f"Unsupported plan format: {kind}")
            duals = {key: point[key] for key in ("alpha", "beta")}
            side_duals = [point[f"w{i}"] for i in range(len(problem.rows))]
    duals["w"] = (np.concatenate([np.asarray(engine._h(value), dtype=float).ravel()
                                  for value in side_duals]) if side_duals else np.empty(0))
    if shift is not None and np.any(shift):
        duals["alpha"] = duals["alpha"] + shift * duals["w"]
    _save_plan(root, plan, sparse_output)
    np.savez(root / "duals.npz", **duals)
    result_path = output_dir / "result.json"
    report = json.loads(result_path.read_text(encoding="utf-8"))
    report["deadline_stop"] = _deadline_stop(report, state, bounded)
    if not bounded:
        m, n = state["dup_info"]["reduced"] or problem.shape
        report["free_fraction"] = report["stage"]["nF"] / (m * n)
    result_path.write_text(json.dumps(report), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
