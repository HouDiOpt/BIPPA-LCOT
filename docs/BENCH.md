# Convenience benchmarks

From a source checkout, generate a problem and compare solvers with the public API.

```python
from bippa import solve
from bippa.bench import compare, instance, table

problem = instance("S4", 512)
result = solve(**problem)
table(compare(problem, methods=("bippa", "highs")))
```

```sh
python -m bippa.bench S4 512 --methods bippa,highs
```

The full reproduction adapters are available in the source checkout.

## Families and sizes

The bundled Python generators use seed 1. The archived S1 data uses MATLAB's `rng(480,'twister')`.
Sizes are point counts. For S2 and S3, use `n=L**2`. S3 preprocessing can
remove zero or negligible masses, so the returned matrix can be smaller. S4
and S6 require `n` divisible by eight. S5 requires even `n`.

S1 and S3 require frozen archive inputs at `n = 1024, 4096, 16384`.
S3 uses a right-hand side computed from certified endpoint solves.

| API name | Paper label | Problem |
| --- | --- | --- |
| S1 | B1 | Gaussian-mixture capacity transport |
| S2 | B2 | Unit-square grid capacity transport |
| S3 | C1 | DOTmark Pareto transport with a squared-distance budget |
| S4 | C3 | Exact rowwise balanced allocation |
| S5 | D3 | Bounded ranking with midpoint diversity thresholds |
| S6 | D2 | Exact rowwise balanced allocation with product caps |
| S7 | D1 | Bounded Gaussian transport with four scalar inequalities and one scalar equality |

`families()` returns the API names and descriptions. Catalog sizes use the
verified frozen input when available. Extract the archive described in
[the reproduction guide](../reproduce/README.md) under `reproduce/`, or set
`BIPPA_BENCH_INPUTS` to the extracted `inputs/` directory containing
`<catalog digest>/lcot/manifest.json` and `arrays.npz`. For a wheel
installation, also set `BIPPA_BENCH_CATALOG` to the path to
`reproduce/benchmark.json` from the matching release. Keep the release's
`inputs.json` beside `benchmark.json` for checksum verification.

S2, S5 and S7 have modules in `bippa/bench/generators`. S4 uses the bundled
benchmark generator. S6 uses the reproduction generator in a source checkout.
The frozen S5 inputs cover
`n = 4096, 16384`. S7 can be generated at `n = 1024, 4096, 16384` using
the paper's certified L1 endpoints. Optional overrides are listed below.

| Variable | Value |
| --- | --- |
| `BIPPA_BENCH_WU_GENERATOR` | Path to an alternative S2 generator script |
| `BIPPA_BENCH_S5_GENERATOR` | Path to an alternative S5 generator script when generating inputs |
| `BIPPA_BENCH_S7_GENERATOR` | Path to an alternative S7 coefficient replay script for `paper_input_digest` |
| `BIPPA_BENCH_DOTMARK` | Path to the extracted [DOTmark dataset](https://www.stochastik.math.uni-goettingen.de/DOTmark/) containing the `GRFmoderate` CSV directory |

The convenience API materializes costs and scalar side rows as dense
matrices, so memory grows quadratically.

## Input digests

`paper_input_digest(family, n)` returns the composite distribution SHA-256.
Use the `distribution_sha256` field in the
[input index](../reproduce/inputs.json) for the corresponding catalog entry.
The function verifies the distributed file hashes before checking the model
arrays. S2, S4, S5, S6 and S7 replay their arrays with their respective
generators. S1 checks the frozen MATLAB data. S3 can replay from the DOTmark
CSVs using the archived endpoints and otherwise checks the frozen arrays.

When all regenerated NumPy payloads are byte-identical, the digest uses the
verified archive's ZIP container. This preserves the digest across ZIP
header and compression implementations.

## Comparison records

- The objective is the original cost contracted with the returned plan.
- Max primal violation is the largest absolute marginal error, nonnegativity
  violation, finite-cap excess, or side-row violation. Equality uses absolute
  error and inequalities use their one-sided positive excess.
- Relative gap is `(objective - best) / max(abs(best), 1e-12)`. The reference
  is the smallest finite objective among returned plans with max primal
  violation at most `tol`. Other records have no relative gap.
- `wall_time` is elapsed seconds per method, including method import,
  model construction, solve, plan extraction and common evaluation.
  Instance generation is outside this clock.
- `solve_time` is populated only for BIPPA, from its solver-reported clock.
- HiGHS uses the benchmark's native PDLP adapter when `highspy` is importable,
  with SciPy HiGHS dual simplex as the fallback. An installed package (no
  `reproduce/` checkout) runs the same PDLP settings through `highspy`
  (backend `highspy-pdlp`), and POT runs the benchmark worker's `ot.emd` call. The explicit `scipy` method
  always uses dual simplex. Gurobi uses the benchmark's dual-simplex adapter.
- Missing optional packages and unavailable Gurobi licenses produce skipped
  rows. POT EMD is skipped for capped instances and instances with side rows.
  The POT worker has a wall-time limit. The other methods receive
  `time_limit` as a solver budget.

Paper timings come from [the fixed reproduction environment](../reproduce/README.md).
