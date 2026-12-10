# BIPPA user guide

[Quick install and test](../README.md#install) · [Installation](INSTALL.md) · [Paper reproduction](../reproduce/README.md)

## Python interface

```python
def solve(
    cost, a, b, *,
    side=(), upper=None, upper_factor=None,
    device="cpu", tol=1e-8, time_limit=3600,
    verbose=1, log_file=None, plan_format="dense", worker="auto",
): ...
```

- `cost` is a finite $m\times n$ matrix. The marginals `a` and `b` have
  lengths $m$ and $n$, respectively, with positive finite entries and equal
  total mass $s$ to relative tolerance $10^{-12}$. Supply the side
  right-hand sides and explicit capacities in the same units as the plan.
- `SideConstraint(D, rhs, sense)` takes a finite matrix with the same
  shape as `cost` and a finite scalar right-hand side. All side constraints
  accept `"eq"` (default), `"le"` (at most), and `"ge"` (at least).
  SciPy sparse coefficient matrices are converted to dense matrices for
  the solver.
- `RowwiseConstraint(V, X, rhs, sense)` takes $V$ of shape $n\times k$
  and $X$ and `rhs` of shape $m\times k$. For each $(i,t)$, the left-hand
  side is $\sum_j P_{ij}(V_{jt}-X_{it})$. A sole rowwise family with
  $k=1$ uses the compact rowwise solver path. With multiple features or
  other side constraints, BIPPA encodes the entries as rank-one scalar
  rows. The full phase forms each such row as an $m\times n$ matrix, so
  the total number of these rows times $mn$ is limited to $2^{27}$.
- `LowRankConstraint(F, G, rhs, sense)` takes $F$ of shape $r\times m$,
  $G$ of shape $r\times n$, and `rhs` of shape $(r,)$. Row $l$ has
  coefficient matrix $F_{l,:}^\top G_{l,:}$, so its left-hand side is
  $\sum_{i,j}F_{li}P_{ij}G_{lj}$. This uses the solver's scalar
  rank-one row representation, with the same size limit.
- `upper` is a nonnegative matrix with the same shape as `cost`. A zero
  fixes the corresponding plan entry to zero. Use `float("inf")` or `[]`
  for individual uncapped entries. Omit `upper` or pass `upper=[]` to
  omit all caps.
- BIPPA detects product capacities of the form $U=\kappa ab^\top/s$
  and uses its specialized path. You can also pass `upper_factor=kappa`
  in place of the matrix. This sets each capacity to $\kappa$ times the
  corresponding entry of the independent plan with mass $s$.

Use rowwise or low-rank families with no capacities or with product capacities.
A general capacity matrix requires plain `SideConstraint` rows.
On the unbounded GPU path, families lowered to scalar rows may include
inequalities when the model has at most four scalar rows in total.

Supply either `upper` or `upper_factor`. If supplied, `upper_factor` must
be finite and at least one. The accuracy tolerance `tol` must lie strictly between
zero and one. The positive `time_limit` sets the solver budget in seconds.

- `verbose=1` prints a problem summary, full-phase summary, a live row for
  each reduced-phase step, and a final summary. A dash marks a value the
  solver did not record for that step. Use `verbose=0` for silent stdout or
  `verbose=2` for a timing breakdown and the solver's JSON summary
  when available.
- `log_file` accepts a string or path-like object and overwrites the file
  with the same log. With `verbose=0`, the file receives the level-1 log.
- `plan_format="sparse"` returns the same transport plan as a
  `scipy.sparse.csr_matrix`. The default `"dense"` returns a NumPy array.

With `worker="auto"` (the default) or `worker="fork"`, BIPPA starts a preloaded
server on the first solve on Linux and forks a separate child for each solve.
Both settings use a fresh interpreter on other platforms or when the server is
unavailable or the process environment or current directory has changed since
startup. Use `worker="fresh"` to start a fresh interpreter for every solve.

## Python example

```python
from bippa import SideConstraint, solve

result = solve(
    cost=[[0.0, 2.0], [1.0, 0.0]],
    a=[0.4, 0.6],
    b=[0.5, 0.5],
    upper=[[0.35, float("inf")], [0.50, 0.60]],
    side=(
        SideConstraint([[1.0, 0.0], [0.0, 1.0]], 0.66),
        SideConstraint([[0.0, 1.0], [0.0, 0.0]], 0.15, "le"),
    ),
)

print(result.plan)
print(result.objective, result.certified, result.eta_max)
```

## Reading the result

The [Python example above](#python-example) prints the plan, followed by
the objective, certification flag, and residual. The plan and objective
are shown rounded.

```text
[[0.28 0.12]
 [0.22 0.38]]
0.46 True <eta_max>
```

The value of `eta_max` can vary. For a certified run it must be at most
the requested `tol` (`1e-8` by default).

- `plan` is the transport matrix and `objective` is its cost.
- `residuals` reports `eta_p`, `eta_d`, and `eta_g` in the original
  problem coordinates. `eta_max` is the error used in the accuracy check.
- `certified` indicates that the solver succeeded, the objective is
  finite, and `eta_max <= tol`. Check it before using the plan.
- `status` is `"optimal"` for a certified result, `"time_limit"` for an
  uncertified solve that stopped at its deadline, or `"inaccurate"` for
  other uncertified solves. An uncertified fixed plan has status `"error"`.
  Worker failures raise `RuntimeError`.
- `duals` contains the NumPy vectors `alpha` (length $m$), `beta` (length
  $n$), and the side multipliers `w`. With only plain `SideConstraint`
  objects, `w` is a single NumPy vector. When a rowwise or low-rank
  family is present, `w` is a list in input order, with one array per
  object shaped like its `rhs` (a zero-dimensional array for a scalar).
  The multipliers
  use the original input coordinates and cost scale. For side coefficient
  matrices $A_l$, the reduced cost is
  $S_{ij}=C_{ij}+\alpha_i+\beta_j+\sum_l w_l(A_l)_{ij}$.
  The multiplier for a `"le"` row is nonnegative and the multiplier for a
  `"ge"` row is nonpositive at a dual-feasible point.
  With distinct lower and upper bounds, $S$ is nonnegative at the lower
  bound, nonpositive at a finite upper bound, and zero in the interior at
  optimality. `duals` is `None` on the fixed-plan path.
- `solve_time` reports the solver's elapsed time in seconds. `wall_time`
  includes subprocess startup, input and output handling, and solver time.
- `info` contains `full_phase` with `iterations` and `seconds`,
  `reduced_phase` with `steps` and `seconds`, and the reduced-phase totals
  `newton` and `cg`. It also reports `free_fraction` when available.
- `backend` identifies the solver route. `version` gives the package version.

See [the rowwise example](../examples/rowwise.py) for a product-capacity
model with a side constraint for every source row. For a separate
command-line example, see [Check the installation](INSTALL.md#check-the-installation).

## Plain OT on two grids (BIPPA-2D)

For plain OT with the squared Euclidean cost between two images on the same
$L\times L$ grid ($m=n=L^2$, no side constraints and no capacities), the
solver has a grid route that uses the separable structure of the cost in the
full phase. It is off by default and is switched on from the command line:

```sh
python bippa/_frozen/run.py INPUT_DIR {cpu,gpu} OUT --grid2d
```

`INPUT_DIR` is one of the frozen benchmark inputs (see the
[reproduction guide](../reproduce/README.md)). On any other problem the
switch has no effect, and without it every run is unchanged. The Python
interface `solve()` does not use the grid route.
