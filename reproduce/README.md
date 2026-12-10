# Reproduce the numerical experiments

## Rebuild the paper tables and figures

From the repository root, install NumPy, Matplotlib, and `pdflatex` with
TikZ and the `standalone` class. Then run:

```sh
python reproduce/render_paper.py --output out/paper
```

The command reads the archived records and produces Tables 1–6 and
Figures 1–5 of the paper, and Tables S1–S7 of
[`results/detailed_results.pdf`](../results/detailed_results.pdf),
whose LaTeX source is in [`results/source/`](../results/source/).
No solver license is required for this step. Pass `--record-log PATH`
to append the record IDs used to render the output.

### Output index

| Paper item | Contents | Output file |
|---|---|---|
| Table 1 | Test problems | `out/paper/tables/table-01.tex` |
| Table 2 | Compared methods | `out/paper/tables/table-02.tex` |
| Table 3 | CPU headline results | `out/paper/tables/table-03.tex` |
| Table 4 | GPU headline results | `out/paper/tables/table-04.tex` |
| Table 5 | Comparison with BADMM on class A | `out/paper/tables/table-05.tex` |
| Table 6 | BIPPA iteration and identification statistics | `out/paper/tables/table-06.tex` |
| Table S1 | All CPU methods on classes B–D | `out/paper/tables/table-S1.tex` |
| Table S2 | All GPU methods on classes B–D | `out/paper/tables/table-S2.tex` |
| Table S3 | CPU results on class A | `out/paper/tables/table-S3.tex` |
| Table S4 | GPU results on class A | `out/paper/tables/table-S4.tex` |
| Table S5 | Methods exploiting grid structure | `out/paper/tables/table-S5.tex` |
| Table S6 | Screening on class A | `out/paper/tables/table-S6.tex` |
| Table S7 | Screening on classes B–D | `out/paper/tables/table-S7.tex` |
| Figure 1 | Algorithm flowchart | `out/paper/figures/figure-01.pdf` |
| Figure 2 | Bound identification snapshots | `out/paper/figures/figure-02.pdf` |
| Figure 3 | Performance profiles | `out/paper/figures/figure-03.pdf` |
| Figure 4 | Runtime breakdown | `out/paper/figures/figure-04.pdf` |
| Figure 5 | Original-problem residuals by iteration | `out/paper/figures/figure-05.pdf` |

On C1 with the GPU and m = n = 16384, the solver accumulates the stage times of
the coarse and the fine level in one counter. The reduced phase of this bar in
Figure 4 is divided by the shares measured in a rerun of the same cell (same
package, input and lane, 45 steps and identical residual) that recorded the
counter at the end of the coarse level with `drivers/phase_split_hook.py`. The
rerun is stored in `records/c1_gpu16384_split.json`.

### Records behind the BIPPA entries

The retained BIPPA records contain 54 accurate cells for classes B–D and
16 for class A. The `bippa2d` entries in `records/grid_methods.json` contain
16 class A cells from the `--grid2d` route. Provenance files identify the
records and solver sources.

| Catalog family | Paper problem |
| --- | --- |
| `OT_WN` | A1 |
| `OT_CI` | A2 |
| `S1` | B1 |
| `S2` | B2 |
| `S3` | C1 |
| `A1` | C2 |
| `S4` | C3 |
| `A3` | C4 |
| `S7` | D1 |
| `S6` | D2 |
| `S5` | D3 |

The accuracy tiers use tolerances of `1e-5` (M) and `1e-8` (H). Each run
uses one CPU thread, FP64 certification on the original problem, a
3600-second solve limit, and a 64 GiB host memory limit.
`reproduce/drivers/ours_formal_run.py` computes the reported BIPPA time
according to the catalog's `mode`.

| Mode | Reported time |
| --- | --- |
| `run` | Wall time from the wrapper's first clock reading through the driver's return, including imports, input loading and kernel setup. Reported driver audit and solution writes are deducted. Saving the returned point in the wrapper and independent benchmark evaluation take place afterward. |
| `lcot2d` | Driver total starting after the first phase-I solver construction, plus duplicate detection and reduction time and all timed `phase1.make` calls. Process startup, imports, input loading, earlier warm-up, the driver's final audit, solution serialization and independent benchmark evaluation are outside this window. |

Reported simplex cells use the tier-H run in both tiers. The interior-point methods
and Gurobi PDHG use crossover-off results in tier M and crossover-on
results in tier H where applicable. The recorded method settings and
[solver parameters](../PARAMETERS.md) specify the remaining options.

## Verify the original inputs

The archive contains 28 frozen inputs. The 514 benchmark cells reference
22 of them. Download the archive from the GitHub release [v1.0.0](https://github.com/HouDiOpt/BIPPA-LCOT/releases/tag/v1.0.0).
Extract the release asset from the repository root.

```sh
tar -xzf bippa-lcot-inputs-v1.0.0.tar.gz -C reproduce
```

The archive extracts to `reproduce/inputs/`. Use `--inputs` to point to
the extracted `inputs/` directory if you unpack it somewhere else.

Run all commands below from the repository root. The following check
verifies the input checksums without launching a solver.

```sh
python reproduce/rerun.py --inputs /path/to/inputs --verify-inputs
```

## Rerun one comparison from Table 3

Start with B1 (`n=4096`, tier M, tolerance `1e-5`). The two cells reproduce
the BIPPA and Interior point entries for that row, using the same
original input. The latter entry uses Gurobi barrier without crossover.
This pair runs on CPU and requires [Gurobi set up with a license
for the model size](#gurobi-setup).

```sh
python reproduce/rerun.py --inputs /path/to/inputs \
    --cell bippa_cpu_S1_4096_M \
    --cell gurobi_bar_nox_S1_4096_M \
    --output out/table3-b1-m
```

Read `out/table3-b1-m/summary.jsonl` for both run statuses. Solver results
are written to `out/table3-b1-m/<cell-id>/result.json`. For another
comparison, choose IDs from the [Tables 3 and 4 index](#tables-3-and-4-run-index)
and use a fresh output directory.

## Rerun the full benchmark

Install the [benchmark dependencies](#install-benchmark-dependencies),
including the required third-party software and licenses, before running
all comparisons.

```sh
python reproduce/rerun.py --inputs /path/to/inputs --gpu 0
```

The runner verifies the inputs, processes the recorded cases serially,
and writes solver results and `summary.jsonl` to `out/rerun/` by default.
It uses the recorded accuracy tier, crossover setting, and BIPPA
version. The independent FP64 evaluator in `benchmark/audit/` checks
the original problem coordinates. The recorded solve budget includes any retry. Cases marked `not_run` are listed in
the summary without launching a solver.

Use `--list` to browse the cases, `--platform` to select CPU or GPU, and
repeat `--method` or `--cell` to select several runs. Set `--output` to
a fresh directory on each invocation. Pass `--strict` to exit with a nonzero
status if any rerun status differs from its archived status.

Rerun times and memory use depend on hardware and software builds. The
figure and table renderer uses the archived records.

## Tables 3 and 4 run index

Find the paper row, accuracy tier, size, and method column below. Each
entry gives the exact `--cell` ID from the [benchmark catalog](benchmark.json).

- **Table 3** covers CPU runs at `n=4096` for BIPPA, Simplex, Interior point and First-order.
- **Table 4** covers GPU runs at `n=4096` or `16384` for BIPPA and First-order.
- **Tiers** are M (`1e-5`) and H (`1e-8`).

Each method-class column points to the archived run displayed in the
paper, including the displayed outcome when no method passed. The CPU
simplex column reuses the H run for both tiers. The speedup column is
computed from the archived times and has no separate run ID.

To rerun one CPU cell, replace `CELL_ID` with an ID from the index:

```bash
python reproduce/rerun.py --inputs /path/to/inputs --cell CELL_ID --output out/verify-table3
```

For a GPU cell, add `--gpu 0` and use a fresh output directory:

```bash
python reproduce/rerun.py --inputs /path/to/inputs --cell CELL_ID --gpu 0 --output out/verify-table4
```

Repeat `--cell` to select multiple runs and choose a fresh output
directory on each invocation. The CPU example writes solver results to
`out/verify-table3/CELL_ID/result.json`, and the GPU example writes them
to `out/verify-table4/CELL_ID/result.json`. Read `summary.jsonl` in the
chosen output directory for every selected run's status, including runs
without a per-case result. The published tables use archived results,
and fresh run times depend on the machine.

#### Table 3 · CPU · 4096

| Tier | Paper row | Input family | BIPPA | Simplex | Interior point | First-order |
|---|---|---|---|---|---|---|
| M | A1 | `OT_WN` | `bippa_cpu_OT_WN_4096_M` | `pot_emd_OT_WN_4096_H` | `gurobi_bar_nox_OT_WN_4096_M` | `gurobi_pdhg_nox_OT_WN_4096_M` |
| M | A2 | `OT_CI` | `bippa_cpu_OT_CI_4096_M` | `lemon_net_OT_CI_4096_H` | `gurobi_bar_nox_OT_CI_4096_M` | `gurobi_pdhg_nox_OT_CI_4096_M` |
| M | B1 | `S1` | `bippa_cpu_S1_4096_M` | `cplex_ds_S1_4096_H` | `gurobi_bar_nox_S1_4096_M` | `gurobi_pdhg_nox_S1_4096_M_full` |
| M | B2 | `S2` | `bippa_cpu_S2_4096_M` | `cplex_net_S2_4096_H` | `gurobi_bar_nox_S2_4096_M` | `gurobi_pdhg_nox_S2_4096_M_full` |
| M | C1 | `S3` | `bippa_cpu_S3_4096_M` | `cplex_ds_S3_4096_H` | `mosek_ipm_nox_S3_4096_M` | `gurobi_pdhg_nox_S3_4096_M_full` |
| M | C2 | `A1` | `bippa_cpu_A1_4096_M` | `cplex_ds_A1_4096_H` | `gurobi_bar_nox_A1_4096_M` | `gurobi_pdhg_nox_A1_4096_M_full` |
| M | C3 | `S4` | `bippa_cpu_S4_4096_M` | `gurobi_ds_S4_4096_H` | `gurobi_bar_nox_S4_4096_M` | `gurobi_pdhg_nox_S4_4096_M_full` |
| M | C4 | `A3` | `bippa_cpu_A3_4096_M` | `gurobi_ds_A3_4096_H` | `mosek_ipm_nox_A3_4096_M` | `gurobi_pdhg_nox_A3_4096_M_full` |
| M | D1 | `S7` | `bippa_cpu_S7_4096_M` | `gurobi_ds_S7_4096_H` | `mosek_ipm_nox_S7_4096_M` | `gurobi_pdhg_nox_S7_4096_M_full` |
| M | D2 | `S6` | `bippa_cpu_S6_4096_M` | `gurobi_ds_S6_4096_H` | `gurobi_bar_nox_S6_4096_M` | `gurobi_pdhg_nox_S6_4096_M_full` |
| M | D3 | `S5` | `bippa_cpu_S5_4096_M` | `gurobi_ds_S5_4096_H` | `cplex_bar_nox_S5_4096_M` | `gurobi_pdhg_nox_S5_4096_M_full` |
| H | A1 | `OT_WN` | `bippa_cpu_OT_WN_4096_H` | `pot_emd_OT_WN_4096_H` | `gurobi_bar_OT_WN_4096_H` | `gurobi_pdhg_OT_WN_4096_H` |
| H | A2 | `OT_CI` | `bippa_cpu_OT_CI_4096_H` | `lemon_net_OT_CI_4096_H` | `gurobi_bar_OT_CI_4096_H` | `gurobi_pdhg_OT_CI_4096_H` |
| H | B1 | `S1` | `bippa_cpu_S1_4096_H` | `cplex_ds_S1_4096_H` | `mosek_ipm_S1_4096_H` | `gurobi_pdhg_S1_4096_H_full` |
| H | B2 | `S2` | `bippa_cpu_S2_4096_H` | `cplex_net_S2_4096_H` | `mosek_ipm_S2_4096_H` | `gurobi_pdhg_S2_4096_H_full` |
| H | C1 | `S3` | `bippa_cpu_S3_4096_H` | `cplex_ds_S3_4096_H` | `gurobi_bar_S3_4096_H` | `gurobi_pdhg_S3_4096_H_full` |
| H | C2 | `A1` | `bippa_cpu_A1_4096_H` | `cplex_ds_A1_4096_H` | `mosek_ipm_A1_4096_H` | `gurobi_pdhg_A1_4096_H_full` |
| H | C3 | `S4` | `bippa_cpu_S4_4096_H` | `gurobi_ds_S4_4096_H` | `mosek_ipm_S4_4096_H` | `gurobi_pdhg_S4_4096_H_full` |
| H | C4 | `A3` | `bippa_cpu_A3_4096_H` | `gurobi_ds_A3_4096_H` | `cplex_bar_A3_4096_H` | `gurobi_pdhg_A3_4096_H_full` |
| H | D1 | `S7` | `bippa_cpu_S7_4096_H` | `gurobi_ds_S7_4096_H` | `mosek_ipm_S7_4096_H` | `gurobi_pdhg_S7_4096_H_full` |
| H | D2 | `S6` | `bippa_cpu_S6_4096_H` | `gurobi_ds_S6_4096_H` | `mosek_ipm_S6_4096_H` | `gurobi_pdhg_S6_4096_H_full` |
| H | D3 | `S5` | `bippa_cpu_S5_4096_H` | `gurobi_ds_S5_4096_H` | `gurobi_bar_S5_4096_H` | `gurobi_pdhg_S5_4096_H_full` |

#### Table 4 · GPU · 4096

| Tier | Paper row | Input family | BIPPA | First-order |
|---|---|---|---|---|
| M | A1 | `OT_WN` | `bippa_gpu_OT_WN_4096_M` | `pdot_OT_WN_4096_M` |
| M | A2 | `OT_CI` | `bippa_gpu_OT_CI_4096_M` | `hprc_OT_CI_4096_M` |
| M | B1 | `S1` | `bippa_gpu_S1_4096_M` | `hprc_S1_4096_M` |
| M | B2 | `S2` | `bippa_gpu_S2_4096_M` | `hprc_S2_4096_M` |
| M | C1 | `S3` | `bippa_gpu_S3_4096_M` | `cuopt_pdlp_S3_4096_M` |
| M | C2 | `A1` | `bippa_gpu_A1_4096_M` | `cuopt_pdlp_A1_4096_M` |
| M | C3 | `S4` | `bippa_gpu_S4_4096_M` | `hprc_S4_4096_M` |
| M | C4 | `A3` | `bippa_gpu_A3_4096_M` | `cupdlpx_A3_4096_M` |
| M | D1 | `S7` | `bippa_gpu_S7_4096_M` | `cuopt_pdlp_S7_4096_M` |
| M | D2 | `S6` | `bippa_gpu_S6_4096_M` | `hprc_S6_4096_M` |
| M | D3 | `S5` | `bippa_gpu_S5_4096_M` | `hprc_S5_4096_M` |
| H | A1 | `OT_WN` | `bippa_gpu_OT_WN_4096_H` | `gurobi_pdhg_gpu_OT_WN_4096_H` |
| H | A2 | `OT_CI` | `bippa_gpu_OT_CI_4096_H` | `hprc_OT_CI_4096_H` |
| H | B1 | `S1` | `bippa_gpu_S1_4096_H` | `hprc_S1_4096_H` |
| H | B2 | `S2` | `bippa_gpu_S2_4096_H` | `hprc_S2_4096_H` |
| H | C1 | `S3` | `bippa_gpu_S3_4096_H` | `cuopt_pdlp_S3_4096_H` |
| H | C2 | `A1` | `bippa_gpu_A1_4096_H` | `hprc_A1_4096_H` |
| H | C3 | `S4` | `bippa_gpu_S4_4096_H` | `hprc_S4_4096_H` |
| H | C4 | `A3` | `bippa_gpu_A3_4096_H` | `cuopt_pdlp_A3_4096_H` |
| H | D1 | `S7` | `bippa_gpu_S7_4096_H` | `hprc_S7_4096_H` |
| H | D2 | `S6` | `bippa_gpu_S6_4096_H` | `hprc_S6_4096_H` |
| H | D3 | `S5` | `bippa_gpu_S5_4096_H` | `hprc_S5_4096_H` |

#### Table 4 · GPU · 16384

| Tier | Paper row | Input family | BIPPA | First-order |
|---|---|---|---|---|
| M | A1 | `OT_WN` | `bippa_gpu_OT_WN_16384_M` | `pdot_OT_WN_16384_M` |
| M | A2 | `OT_CI` | `bippa_gpu_OT_CI_16384_M` | `pdot_OT_CI_16384_M` |
| M | B1 | `S1` | `bippa_gpu_S1_16384_M` | `hprc_S1_16384_M` |
| M | B2 | `S2` | `bippa_gpu_S2_16384_M` | `hprc_S2_16384_M` |
| M | C1 | `S3` | `bippa_gpu_S3_16384_M` | `hprc_S3_16384_M` |
| M | C2 | `A1` | `bippa_gpu_A1_16384_M` | `hprc_A1_16384_M` |
| M | C3 | `S4` | `bippa_gpu_S4_16384_M` | `hprc_S4_16384_M` |
| M | C4 | `A3` | `bippa_gpu_A3_16384_M` | `hprc_A3_16384_M` |
| M | D1 | `S7` | `bippa_gpu_S7_16384_M` | `hprc_S7_16384_M` |
| M | D2 | `S6` | `bippa_gpu_S6_16384_M` | `hprc_S6_16384_M` |
| M | D3 | `S5` | `bippa_gpu_S5_16384_M` | `hprc_S5_16384_M` |
| H | A1 | `OT_WN` | `bippa_gpu_OT_WN_16384_H` | `pdot_OT_WN_16384_H` |
| H | A2 | `OT_CI` | `bippa_gpu_OT_CI_16384_H` | `pdot_OT_CI_16384_H` |
| H | B1 | `S1` | `bippa_gpu_S1_16384_H` | `hprc_S1_16384_H` |
| H | B2 | `S2` | `bippa_gpu_S2_16384_H` | `hprc_S2_16384_H` |
| H | C1 | `S3` | `bippa_gpu_S3_16384_H` | `hprc_S3_16384_H` |
| H | C2 | `A1` | `bippa_gpu_A1_16384_H` | `hprc_A1_16384_H` |
| H | C3 | `S4` | `bippa_gpu_S4_16384_H` | `hprc_S4_16384_H` |
| H | C4 | `A3` | `bippa_gpu_A3_16384_H` | `hprc_A3_16384_H` |
| H | D1 | `S7` | `bippa_gpu_S7_16384_H` | `hprc_S7_16384_H` |
| H | D2 | `S6` | `bippa_gpu_S6_16384_H` | `hprc_S6_16384_H` |
| H | D3 | `S5` | `bippa_gpu_S5_16384_H` | `hprc_S5_16384_H` |

## Install benchmark dependencies

Use Linux x86-64, Python 3.12, a C++17 compiler, NumPy 2.2.6, SciPy 1.15.3,
Numba 0.64.0 and psutil. GPU tests require an NVIDIA GPU, a matching CUDA
runtime, and the corresponding CuPy build (14.2.0 in the benchmark
environment). Install `nvidia-ml-py` for GPU memory sampling. Several large cells can use most of a 24 GiB GPU or approach
the 64 GiB host process-tree limit. For timed comparisons, bind the command
to an otherwise idle physical CPU core and keep its SMT sibling idle. Use
an exclusively allocated GPU for comparable device-memory measurements.

### Licensed software

| Software | Reproduction requirement |
|---|---|
| Gurobi | Gurobi 13.0.3 and a license that permits the paper's model sizes. Used by the Gurobi comparators. See the setup below. |
| IBM ILOG CPLEX | CPLEX 22.2 Callable Library for DS, barrier and network simplex. Point `BIPPA_CPLEX_LIBRARY` to the licensed installation's `libcplex2220.so`. [Product information](https://www.ibm.com/products/ilog-cplex-optimization-studio) |
| MOSEK | MOSEK Optimizer 11.2.7 with a valid license. Install the corresponding Python package in the benchmark environment. [Licensing](https://www.mosek.com/products/academic-licenses/) |
| MATLAB | MATLAB R2026b with a valid license. Set `BIPPA_MATLAB` if it is off PATH and `BIPPA_MATLAB_LICENSE_ARGS` if your installation requires licensing-mode flags. [Licensing](https://www.mathworks.com/pricing-licensing.html) |

#### Gurobi setup

Install the Python interface in the environment that runs the benchmark.
For the CPU Gurobi comparators, install the paper's version with
`python -m pip install gurobipy==13.0.3`. For Gurobi GPU-PDHG, use the
matching Linux GPU-enabled build of Gurobi 13.0.3 (CUDA 12.9 in the benchmark environment).
[Python installation](https://support.gurobi.com/hc/en-us/articles/360044290292-How-do-I-install-Gurobi-for-Python) ·
[Gurobi downloads](https://www.gurobi.com/product/download-center)

Set up your own license before running the benchmark. The license bundled
with the standard Python installation is limited to LPs with at most 2,000
variables and 2,000 linear constraints. The paper's Gurobi comparisons require
a license that supports the full problem sizes, such as an eligible
full-featured academic license. If you keep your license file outside the
default locations, set `GRB_LICENSE_FILE` to its path.
[Licensing options](https://www.gurobi.com/product/pricing-and-licensing) ·
[License file configuration](https://support.gurobi.com/hc/en-us/articles/360051597492-How-do-I-resolve-a-Model-too-large-for-size-limited-Gurobi-license-error)

To rerun only the S1 CPU barrier comparison, use:

```sh
python reproduce/rerun.py --cell gurobi_bar_nox_S1_4096_M --output out/gurobi-s1
```

### Other comparator dependencies

| Methods | Runtime and configuration |
|---|---|
| HiGHS HiPO/PDLP | HiGHS 1.15.1. HiPO requires a source build with HiPO enabled. Set `BIPPA_HIGHS_GPU_LIBRARY` to the resulting shared library. Install `highspy` for CPU PDLP and use a CUDA-enabled shared library for GPU PDLP. |
| HPR-LP, HPR-LP-C | Use `BIPPA_HPR_JULIA` for Julia 1.10.10 and `BIPPA_HPR_PROJECT` for the HPR-LP project. For GPU, build `reproduce/benchmark/hprc_bridge_total.cpp` against HPR-LP-C 0.1.3 (commit `89d3cc06806b4d31d029f7b5c8591db58219ff6d`) and set `BIPPA_HPRC_BRIDGE`. |
| cuPDLPx, cuOpt | `cupdlpx` 0.3.0 and `cuopt-cu12` 26.10.0. |
| LEMON | Build the two `reproduce/benchmark/lemon_*_bridge.cpp` files with LEMON 1.3.1, Boost headers, and `-O3 -std=gnu++17`. Set `BIPPA_LEMON_NET` and `BIPPA_LEMON_CS` to the resulting executables. |
| POT-EMD, OR-Tools PDLP | Use POT 0.9.5 and the OR-Tools Python environment. Select their interpreters with `BIPPA_PYTHON_OT` and `BIPPA_PYTHON_ORTOOLS`. |
| iEPPA, Dykstra, stabilized Dykstra | MATLAB and the [iEPPA package](https://blog.nus.edu.sg/mattohkc/softwares/ieppa/) via `BIPPA_IEPPA_ROOT`. The Dykstra wrappers in `reproduce/benchmark/matlab/wrappers/` are adapted from this package. |
| Benamou et al. | MATLAB and the original `code/constrained/ConstrainedOT.m` from [BregmanOT on GitHub](https://github.com/gpeyre/2014-SISC-BregmanOT). |
| BADMM and BADMM-2D | Julia 1.13.1 via `BIPPA_OT_JULIA`. The [reference implementation](benchmark/ot/badmm_reference/README.md) is bundled. Override its directories with the optional variables `BIPPA_BADMM_CPU_ROOT`, `BIPPA_BADMM_CPU_ACCEL`, and `BIPPA_BADMM_GPU_ROOT`. Julia project and lock files are in `reproduce/benchmark/ot/`. The BADMM paper is cited as `hou2026otbadmm` in the [paper bibliography](../results/source/references.bib). |
| SqSN, PDOT | Supply the SqSN Julia adapter through `BIPPA_SQSN_ADAPTER` and PDOT.jl at commit `7e1d762` through `BIPPA_PDOT_ROOT`. |
| HOT, HALO, HELLO | HOT source and support modules through `BIPPA_HOT_AUTHOR` and `BIPPA_HOT_ROOT`. HALO commit `1671ae69` with its GPU-targeted cuPDLPx build. HELLO native commit `25eb7d7c`. Set the method-specific interpreters with `BIPPA_PYTHON_HOT`, `BIPPA_PYTHON_HALO`, and `BIPPA_PYTHON_HELLO`. Use `BIPPA_HALO_PYTHONPATH` when HALO is built outside its Python environment. |

BADMM and BADMM-2D hold the penalty at `rho0 = 0.1` in tier H
(`tol <= 1e-8`). Other runs use the adaptive penalty rule. When invoking
the Julia workers directly, set `BADMM_POLICY=fixed` for a fixed penalty.
Direct worker invocations default to `BADMM_POLICY=adaptive`.

Build the HPR-LP-C bridge from the repository root. Set `HPRC_ROOT` to
the HPR-LP-C source directory and `HPRC_BUILD` to the directory containing
the built `libhprlp.so`. Set `CUDA_ROOT` to the CUDA Toolkit directory.
The bridge uses the same C++ ABI selection as the HPR-LP-C benchmark build.

```sh
g++ -shared -fPIC -O2 -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=0 \
    -I"$HPRC_ROOT/include" -I"$CUDA_ROOT/targets/x86_64-linux/include" \
    reproduce/benchmark/hprc_bridge_total.cpp -L"$HPRC_BUILD" -lhprlp \
    -Wl,-rpath,"$HPRC_BUILD" -o reproduce/benchmark/liblcot_hpr_bridge_total.so
export BIPPA_HPRC_BRIDGE="$PWD/reproduce/benchmark/liblcot_hpr_bridge_total.so"
```

Download the iEPPA MATLAB package from its [software page](https://blog.nus.edu.sg/mattohkc/softwares/ieppa/) and set
`BIPPA_IEPPA_ROOT` to the directory containing `ieppa_2d.m` and the other
solver files. Generate the Benamou et al. wrapper before running its cells.

```sh
python reproduce/benchmark/matlab/make_wrappers.py --bregmanot /path/to/ConstrainedOT.m
```

The generator verifies the upstream and generated files against
`reproduce/benchmark/matlab/PINS.json`. The default output is
`reproduce/benchmark/matlab/wrappers/`. Set `BIPPA_MATLAB_WRAPPERS` to use
another output directory for both generation and reruns.

Obtain external solver source trees, executables, and licenses
separately.
