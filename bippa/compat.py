"""POT-style entry points for BIPPA, with host float64 solver inputs."""
from __future__ import annotations

from dataclasses import replace
import sys
import warnings

import numpy as np
from scipy.sparse import issparse

import bippa

__all__ = ["emd", "emd2"]


def _array_backend(value):
    # An input array already has its backend loaded. NumPy callers need no
    # optional imports, even if optional packages are installed.
    for name, array_type in (("torch", "Tensor"), ("cupy", "ndarray"), ("jax", "Array")):
        module = sys.modules.get(name)
        if module is not None and isinstance(value, getattr(module, array_type, ())):
            return module
    return None


def _host_array(value):
    backend = _array_backend(value)
    if backend is not None:
        if backend.__name__ == "torch":
            value = value.detach().to(device="cpu", dtype=backend.float64).numpy()
        elif backend.__name__ == "cupy":
            value = value.get()
        else:
            value = backend.device_get(value)
    return np.asarray(value, dtype=np.float64)


def _restore_plan(plan, reference):
    backend = _array_backend(reference)
    if backend is None:
        return plan
    if backend.__name__ == "torch":
        return backend.as_tensor(plan, dtype=backend.float64, device=reference.device)
    if backend.__name__ == "cupy":
        with reference.device:
            return backend.asarray(plan, dtype=backend.float64)
    # The default JAX configuration can silently downcast host float64.
    enable_x64 = getattr(backend, "enable_x64", None)
    if enable_x64 is None:
        enable_x64 = backend.experimental.enable_x64
    with enable_x64():
        return backend.device_put(plan, reference.sharding)


def _marginal(value, size):
    if value is not None:
        array = _host_array(value)
        if array.shape != (0,):
            return array
    return np.full(size, 1.0 / size, dtype=np.float64)


def _host_constraint(row):
    if isinstance(row, bippa.SideConstraint):
        coefficients = row.coefficients
        if not issparse(coefficients):
            coefficients = _host_array(coefficients)
        return replace(row, coefficients=coefficients, rhs=_host_array(row.rhs))
    if isinstance(row, bippa.RowwiseConstraint):
        return replace(row, V=_host_array(row.V), X=_host_array(row.X), rhs=_host_array(row.rhs))
    if isinstance(row, bippa.LowRankConstraint):
        return replace(row, F=_host_array(row.F), G=_host_array(row.G), rhs=_host_array(row.rhs))
    return row


def _host_upper(upper):
    if upper is None:
        return None
    try:
        return _host_array(upper)
    except (TypeError, ValueError):
        # Let solve handle its alternate syntax using [] for uncapped cells.
        return upper


def _solve(a, b, M, *, upper, side, **options):
    cost = _host_array(M)
    if cost.ndim != 2 or not all(cost.shape):
        raise ValueError("M must be a nonempty cost matrix")
    m, n = cost.shape
    # Keep the solver's positive, equal-mass contract. The wrapper
    # supplies uniform weights for empty inputs and preserves supplied weights.
    return bippa.solve(
        cost, _marginal(a, m), _marginal(b, n),
        upper=_host_upper(upper),
        side=tuple(_host_constraint(row) for row in side),
        **options,
    )


def _warn_uncertified(result):
    if not result.certified:
        warnings.warn(f"BIPPA terminated with status {result.status!r}.", RuntimeWarning, stacklevel=3)


def _result_log(result):
    optimal = result.status == "optimal"
    duals = result.duals
    return {
        "cost": result.objective,
        "u": None if duals is None else -duals["alpha"],
        "v": None if duals is None else -duals["beta"],
        "warning": None if optimal else f"BIPPA terminated with status {result.status!r}.",
        "result_code": int(optimal),
        "status": result.status,
        "residuals": result.residuals,
        "w": None if duals is None else duals["w"],
    }


def emd(
    a, b, M, *, upper=None, upper_factor=None, side=(), log=False, tol=1e-8,
    time_limit=3600, device="cpu", verbose=0,
):
    """Return the float64 transport plan on the array backend and device of M.

    Empty or None marginals are uniform. With log=True, also return the
    objective, NumPy duals and solver status. Gradients are unavailable.
    """
    result = _solve(
        a, b, M, upper=upper, upper_factor=upper_factor, side=side,
        tol=tol, time_limit=time_limit, device=device, verbose=verbose,
    )
    plan = _restore_plan(result.plan, M)
    if log:
        return plan, _result_log(result)
    _warn_uncertified(result)
    return plan


def emd2(
    a, b, M, *, upper=None, upper_factor=None, side=(), log=False, tol=1e-8,
    time_limit=3600, device="cpu", verbose=0,
):
    """Return the transport objective, with the solver log if requested."""
    result = _solve(
        a, b, M, upper=upper, upper_factor=upper_factor, side=side,
        tol=tol, time_limit=time_limit, device=device, verbose=verbose,
    )
    # The objective is the solver's Python float for every backend.
    if log:
        return result.objective, _result_log(result)
    _warn_uncertified(result)
    return result.objective
