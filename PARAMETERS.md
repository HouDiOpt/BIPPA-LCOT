# Parameters and implementation details

This file lists the benchmark solver parameters and implementation details
for `bippa/_frozen/`. Symbols follow the paper:
Algorithm 1 (main loop), Algorithm 2 (steps of the full phase), Algorithm 3
(Newton-CG step of the reduced phase), the fixing rule of Section 2.2 with $\zeta$ and
$\delta$, and Section 5.1.

Three drivers share the engines (dispatch in `run.py`):

| Problems | Driver | Full phase | Reduced phase |
|---|---|---|---|
| Finite upper bounds | `run_cap.py` | `phase1_cap.py` | `engine_cap.py` |
| Unbounded grid problem with Manhattan cost and one dense side row | `c2f.py` | `phase1.py` | `engine_unbounded.py` |
| Other unbounded problems | `lcot2d.py` | `phase1.py` | `engine_unbounded.py` |
| Plain OT on two equal grids, BIPPA-2D (`--grid2d`) | `lcot2d.py` | `gridot.py` (separable steps) | `engine_unbounded.py` |

## Algorithm 1 and data handling

| Item | Value | Code |
|---|---|---|
| Initial proximal parameter $\rho_0$ | 0.3 | `beta0` in `phase1.py`, `phase1_cap.py` |
| Decrease factors $\theta_1$, $\theta_2$ | 0.5 (at most two Newton steps), 0.7 (otherwise) | `DECAY`, `DECAY_SLOW`, `NQ_SLOW = 2` |
| Cost scaling | $\|C\|_\infty = 1$ | drivers |
| Initial point | $P^0 = ab^\top$ | drivers |
| Aggregation of identical rows and columns | `lcot2d.py` and `run_cap.py` detect duplicates and expand the solution to its original shape | `dup.py`, `dupb.py` |

**Stopping on the original problem after aggregation.** On the aggregated
route of `lcot2d.py`, $\eta_{\max}$ is evaluated on the original problem.
If it exceeds tol, the reduced phase continues with
$\mathrm{tol}_{\rm red} \leftarrow \mathrm{tol}_{\rm red}\cdot 0.5\,\mathrm{tol}/\eta_{\max}^{\rm orig}$,
at most 2 times (`DUP_RECHECKS`).

## Full phase (Algorithm 2)

| Item | Value | Code |
|---|---|---|
| Inner steps $K$ | 10 | `K_max` |
| Inner tolerance factor | 0.3 | `theta` |
| Multiplier update | $s=1.0$ on unbounded routes, $s=1.5$ on bounded routes with side rows | `relaxation`, `phase1.py`, `phase1_cap.py` |

The relaxation factor acts in the update of the Phase I splitting
multipliers following the side-row solve. In the vector route, the
side-row multiplier is updated by $(1-s)z+s\rho w$ for the side-root
value $w$. The previous marginal splitting multiplier is multiplied by
$1-s$.

**Residual balancing.**
- The proximal parameter is multiplied or divided by 3 when one of the primal and dual residuals exceeds 5 times the other.
- The parameter is kept in $[10^{-5}, 10]$, and the rule is applied at every step.
- The dual residual is $\max(\eta_d,\eta_\kappa)$.
- Code: `phase1.py`, `phase1_cap.py`, `unified_rule.py`.

**Start rule.**
- The first step is a trial at $\rho = 0.01$.
- It is kept if $\eta \le 10^{-2}$; otherwise the run restarts at $\rho_0 = 0.3$.
- Code: `start_rule.py`.

**Coarse-grid start.** For a full, even-sided grid with Manhattan cost
and a single squared-distance side row, `c2f.py` uses one level of
$2\times2$ coarsening by default when $L \ge 128$ ($m=n\ge16384$).
The coarse solve uses tolerance $10^{-6}$ and the usual Phase I start
rule. The fine reduced phase starts at $\rho=10^{-4}$ from the lifted
coarse point and witness. When the coarsening gate fails, Phase I runs on
the original grid. In this driver Phase I switches when
$\eta_{\max} \le 10^{-3}$ (`--switch`) or stops when the best residual
has failed to halve over 50 iterations. There is no duplicate-row or
duplicate-column aggregation in this driver.

**Single precision on the GPU.** Single precision is used only while $\eta > 10^{-5}$:
- in the projection with finite bounds and side rows;
- in the sigmoid evaluation of the bounds-only roots, with double-precision sums;
- in the dense-$U$ kernel.

For finite bounds with `uniform_pcg64` side rows, the GPU computes the
coefficients from the recorded seed and stream offset when a kernel needs
them. The procedural rows avoid storing a full dense coefficient matrix
per side row (`procedural_rows.py`, `pcg_gpu.py`).

## Slack variables of the inequality side constraints

Each inequality side constraint $\ell\in\mathcal I$ carries a slack $s_\ell$
with the entropy kernel, $A_\ell(P) + s_\ell = c_\ell$.

| Item | Value | Code |
|---|---|---|
| Scaling $\kappa_{\rm s}$, full phase | $\|A_\ell\|_\infty = 10^{-2}$ (relative to $\|C\|_\infty = 1$) | `GAMMA_FACTOR = 0.01`, `slack_rule.py` |
| Scaling $\kappa_{\rm s}$, reduced phase | $\|A_\ell\|_\infty = 1$ | `GAMMA_RULE = 'scale'`, `GAMMA_FACTOR = 1.0` |
| Upper bound $V_\ell$ | $c_\ell - \sum_i a_i \min_j A_\ell(i,j)$ | `slack_rule.py` |
| Initial slack | $s^0_\ell = \max\{c_\ell - A_\ell(P^0),\ 10^{-4}V_\ell\}$ | `DELTA0`, `S0_DELTA` |
| Floor in the full phase | $s_\ell \ge 10^{-12} V_\ell$ | `FLOOR` |
| Fixing in the reduced phase | $s_\ell$ is fixed at 0 when its multiplier exceeds $\zeta$ and $s_\ell < 10^{-2} V_\ell$; it is released at $10^{-4}V_\ell$ when the multiplier becomes negative | `DELTA_SLACK`, `S0_DELTA` |

At the switch, the reduced phase continues the slacks of the full phase
(their ratio $s_\ell/V_\ell$, floored at $10^{-4}$; `SLACK_HANDOFF`). On the
unbounded routes, the first reduced step starts the inequality multipliers
at their positive part (`SLACK_WARM_CLIP`).

## Switching rule

| Symbol | Value | Code |
|---|---|---|
| Free fraction threshold | 0.3 | `GATE_F` |
| Lowest $\eta$ for the switch | $10^{-5}$ | `SWITCH_MIN` |
| Flatness factor | 0.95 | `GATE_FLAT` |
| Flatness window | 5 | `GATE_WIN` |
| Rows sampled for the free fraction | 8 evenly spaced blocks of up to 128 rows | `GATE_BLOCKS`, `GATE_ROWS` |

In addition to the main test, the code uses the following conditions:
- The test is checked only once $\eta \le 10^{-3}$ (`--switch`).
- The full phase also stops when the best $\eta$ has not halved over 50 iterations.
- For finite bounds, the estimated screened set must fit the memory budget
  (160 bytes per entry, using 80% of the available memory). The CPU reads
  `MemAvailable`. The GPU also accounts for its memory-pool limit.
  A residual of $\eta \le 10^{-7}$ forces the switch.

**Phase I recovery.** `lcot2d.py` on the vector route and `run_cap.py` can
restart once with the balancing bounds both set to the initial
$\rho=0.3$. This occurs on a side-root failure, on a no-progress stop
at the $\rho$ floor with no better armed point, or after an uncertified
reduced solve if time remains. An armed point is saved when the residual
is below the switch threshold but the free-set gate has yet to pass.
If Phase I stops at a worse residual, the drivers can restore the best
saved armed point and its $\rho$. The bounded driver starts saving these
points after 40 iterations (`ARM_KEEP`).

## Identification

| Symbol | Value | Code |
|---|---|---|
| Screening threshold $\zeta$ | $10^{-3}$; $10^{-5}$ for row-wise inequality rows with nonzero right-hand side | `TAU`, `TAU_RW` |
| Ratio threshold $\delta$ | $10^{-2}$ (bounded problems); not used without upper bounds | `DELTA_B`; `DELTA=1e30` |
| Entries kept per row / per column | 2 / 1 (cheapest column entry) | `SEED` |
| Entries kept per dense side row | 8 per row and per column | `FEAS`, `WIT` |

## Reduced phase (Algorithm 3)

| Symbol | Value | Code |
|---|---|---|
| Tolerance $\varepsilon_k$ | $0.5\min(\eta_{\rm best},\varepsilon_{k-1})$, at least $10^{-13}$ | `THETA`, `SUMMABLE` |
| Armijo constant $\mu$ | $10^{-4}$, halving, at most 60 trials | engines, line search |
| Pricing cap | 60 | `LOGCAP` |
| Shrinking | $\zeta_{\rm sh}=10^{-3}$, $\varepsilon_{\rm sh}=10^{-14}$ | `SHRINK`, `SHRINK_RHO`, `ZDROP` |
| Start value of entries that enter $\mathcal R$ | $\bar z = 30$ | `ZCAP` (bounded); `NEW_LOG` (unbounded) |
| Newton steps per reduced step, at most | 60 | `NEWTON_MAX` |
| Reduced steps, at most | 80 | `MAX_STEPS` |

**Rejected steps.**
- A step is rejected when the inner error exceeds 100 times $\varepsilon_k$ or when it reaches the Newton cap.
- A rejected step is never kept: the previous point is restored and the step is redone with $3\rho_k$, at most 3 times.
- Code: `INNER_FAIL`, `NEWTON_MAX`, `REJECT`, `RETREAT_FACTOR`, `RETREATS`.

**Inexact Newton.**
- PCG stops at the Eisenstat–Walker tolerance $\max(\min(0.1,\sqrt{\|r\|})\|r\|,\ 0.5\,\varepsilon_k\,\|(a,b)\|)$, with at most 100 iterations.
- PCG uses a Jacobi preconditioner with ridge $10^{-8}$.
- After two consecutive PCG failures, the reduced solver builds a factor
  of the active-entry Schur block. For each transport row $i$, let $c_i$
  count entries with $H_{ij} \ge 10^{-10} a_i$. The sparse test is
  $\sum_i c_i^2 + n \le 0.05 n^2$.
- On the CPU and on the GPU without side-inequality slacks, a block that
  passes the sparse test takes the sparse route (SuperLU on CPU, sparse
  solve on GPU). Blocks that fail the test use dense Cholesky for
  $n \le 16384$. With side-inequality slacks on the GPU, the bounded
  route uses dense Cholesky up to that size regardless of the sparse test.
  The unbounded route still tries a sparse factor first for blocks that
  pass the test and allows dense Cholesky if the sparse factor fails.
- For dense Cholesky, the Gram matrix is built from a dense product in FP32
  when the active-row pair count times the number of Gram factors exceeds
  $10^8$ (one factor for marginal rows alone, two when the rowwise operator
  is present). Otherwise, the Gram matrix is formed by sparse matrix
  multiplication in FP64 and then factored by dense Cholesky in FP64.
  PCG runs in FP64. The preconditioner is refreshed when PCG exceeds ten
  iterations.

**Null directions of the Newton system.** Besides $(e_m,-e_n,0)$, when every
row of $P$ has an equality side constraint $(Pg)_i=c_\ell$ with a common vector
$g$, the direction that adds $e_m$ to the multipliers of these constraints and
$-g$ to $\beta$ is also projected out.

**Safeguards.**
- The line search evaluates $\exp(\min(z,700))$.
- The first trial step is clipped so that $|\Delta z|\le 30$ entrywise.
- A ridge $10^{-12}$ is added to $D_i$.

**Pre-Newton work.**
- Unbounded problems: one exact row root and one exact column root, then one local Newton step per iteration.
- Bounded problems: no pre-Newton sweeps.

**Pricing.**
- Unbounded problems: at most 16 entries per row are added, and the increase of $\rho$ is capped at $\max(\rho,\rho_0)$.
- Bounded problems: re-screening with threshold $10^{-4}$.

**Termination of the reduced phase.**
- The reduced phase stops after `MAX_STEPS` steps, at the time limit, on a failed step after 3 retries, or on a nonfinite value.
