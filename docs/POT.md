# Switching from POT to BIPPA

BIPPA accepts the same positional calls as POT, `emd(a, b, M)` and
`emd2(a, b, M)`. POT-specific options such as `numItermax` and `numThreads`
are not accepted. BIPPA also supports
per-entry capacities and linear equality or inequality constraints on the
transport plan.

| POT call | BIPPA equivalent |
| --- | --- |
| `ot.emd(a, b, M)` | `bippa.emd(a, b, M)` |
| `ot.emd2(a, b, M)` | `bippa.emd2(a, b, M)` |
| `ot.partial.partial_wasserstein(a, b, M, m=s)` | `bippa.emd(a_ext, b_ext, M_ext, upper=U)` with the dummy-point extension below |

If your code imports `emd` directly, switch the import to
`from bippa import emd`. See [the POT swap example](../examples/pot_swap.py).

Passing `[]` or `None` for either marginal gives uniform weights with total
mass one on that side. Explicit marginals must be strictly positive and both
sides must have the same total mass.

Use `upper=U` for per-entry capacities or `upper_factor=kappa` for the product
bound `kappa * outer(a, b) / sum(a)`. Use `side=(SideConstraint(A, rhs, sense),)`
to constrain the sum of `A * G` elementwise, with sense `"eq"`, `"le"` or
`"ge"`.

## Arrays and devices

`emd` returns a float64 plan with the array type and device of the cost
matrix `M`. It supports NumPy, PyTorch (CPU or CUDA), CuPy, and JAX. The inputs
pass through host NumPy float64 arrays. The `device` argument selects the
BIPPA solver device (`"cpu"` or `"gpu"`) independently of the input device.
The functions do not support gradients. `emd2` returns a Python float.

## Logs and duals

With `log=True`, both functions also return a dictionary with `cost`, `u`,
`v`, `warning`, `result_code`, `status`, `residuals`, and `w`. The result
code is 1 for `"optimal"` and 0 otherwise. The warning is `None` when optimal
and describes the status otherwise. With `log=False`, an uncertified
result emits a `RuntimeWarning` with its termination status.

BIPPA writes the reduced cost as `M[i, j] + alpha[i] + beta[j]`, plus the
weighted side coefficients when present. POT writes it as
`M[i, j] - u[i] - v[j]`, so the log reports `u = -alpha` and `v = -beta`.
For ordinary OT this gives `u[i] + v[j] <= M[i, j]`, with equality on
positive plan entries at optimality. The side duals `w` retain BIPPA's
convention. The duals are host NumPy arrays (grouped by constraint family for
`w` when applicable), or `None` when the solve has no duals.

## Partial transport

For a prescribed mass `0 < s < min(sum(a), sum(b))`, append a dummy row of
mass `sum(b) - s` and a dummy column of mass `sum(a) - s`. Give both zero
costs and set `U[-1, -1] = 0` with `+inf` everywhere else. Take
`G_ext[:-1, :-1]` as the partial plan. The dummy row supplies the unused
target mass, and the dummy column receives the unused source mass. See
[the partial transport example](../examples/partial.py).
