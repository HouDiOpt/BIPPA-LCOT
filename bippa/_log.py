"""Formatting and framing for the public solver log."""

PREFIX = "BIPPA_LOG "
FULL_HEADER = "Full phase"
REDUCED_HEADER = "Reduced phase"

_COLUMNS = (
    ("Step", "it", 5, "d"), ("Rho", "rho", 10, ".2e"),
    ("Primal", "pobj", 12, ".4e"), ("Dual", "dobj", 12, ".4e"),
    ("eta_p", "eta_p", 10, ".2e"), ("eta_d", "eta_d", 10, ".2e"),
    ("eta_g", "eta_g", 10, ".2e"), ("eta_max", "eta_max", 10, ".2e"),
    ("|R|", "nF", 10, "d"), ("Newton", "newton", 6, "d"),
    ("CG", "pcg", 7, "d"), ("Time (s)", "t", 9, ".3f"),
)


def columns(row):
    """Columns that the engine reports; the step key is always shown."""
    return tuple(c for c in _COLUMNS if c[1] == "it" or row.get(c[1]) is not None)


def step_header(cols):
    return " ".join(f"{label:>{width}}" for label, _, width, _ in cols)


def _value(value, spec):
    return "-" if value is None else format(value, spec)


def banner(version, shape, equalities, le_rows, ge_rows, upper_factor, finite_bounds, device, tol, time_limit):
    bounds = "none"
    if finite_bounds is not None:
        bounds = f"general matrix ({finite_bounds} finite entries)"
    elif upper_factor is not None:
        bounds = f"product kappa*a*b^T (kappa={upper_factor:g})"
    return (
        f"BIPPA {version}  Bregman proximal point method with bound identification",
        f"Problem: {shape[0]} x {shape[1]}  Side constraints: {equalities} eq, {le_rows} le, {ge_rows} ge",
        f"Bounds: {bounds}  Device: {device}  Tol: {tol:g}  Time limit: {time_limit:g} s",
    )


def step(row, cols):
    return " ".join(
        f"{_value(row.get(key), spec):>{width}}" for _, key, width, spec in cols
    )


def full_summary(phase):
    iterations = _value(phase.get("iterations"), "d")
    seconds = _value(phase.get("seconds"), ".3f")
    eta = _value(phase.get("eta"), ".2e")
    return f"  Iterations {iterations}  Time {seconds} s  Eta {eta}  Reason {phase['reason']}"


def summary(result):
    full, reduced = result.info["full_phase"], result.info["reduced_phase"]
    residuals = result.residuals
    return (
        f"Status: {result.status}  Objective: {result.objective:.9g}",
        f"eta_p {residuals['eta_p']:.2e}  eta_d {residuals['eta_d']:.2e}  "
        f"eta_g {residuals['eta_g']:.2e}  eta_max {result.eta_max:.2e}",
        f"Total time {result.solve_time:.3f} s  Wall time {result.wall_time:.3f} s",
        f"  Full phase: {full['seconds']:.3f} s, {full['iterations']} iterations",
        f"  Reduced phase: {reduced['seconds']:.3f} s, {reduced['steps']} steps",
        f"  Newton steps {result.info['newton']}  CG iterations {result.info['cg']}",
    )


def timing(report):
    fields = {
        "full": report.get("phase1", {}).get("seconds", 0.0),
        "reduced": report.get("stage_seconds", 0.0),
        "presolve": report.get("dup", {}).get("seconds"),
        "full_build": report.get("phase1", {}).get("build_seconds"),
        "screen": report.get("stage", {}).get("screen_seconds"),
        "audit": report.get("audit_seconds"),
        "point_save": report.get("point_save_seconds"),
    }
    fields.update(report.get("phase_times", {}))
    fields.update(report.get("stage", {}).get("times", {}))
    return "Timing breakdown (s): " + "  ".join(
        f"{key}={value:.3f}" for key, value in fields.items() if value is not None
    )
