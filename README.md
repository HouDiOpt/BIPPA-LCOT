<img src="docs/assets/bippa-logo.png" alt="BIPPA" width="320">

# Linearly Constrained Optimal Transport

[![Version 1.0.0](docs/assets/badge-version.svg)](pyproject.toml)
[![Documentation: User guide](docs/assets/badge-docs.svg)](docs/README.md)
[![Reproduction: Paper](docs/assets/badge-reproduction.svg)](reproduce/README.md)

[Features](#features) · [Install](#install) · [Documentation](docs/README.md) · [Reproduce](reproduce/README.md) · [Detailed results](results/detailed_results.pdf) · [Parameters](PARAMETERS.md) · [License](LICENSE) · [Citing](#citing)

BIPPA is a Python solver for linearly constrained optimal transport. It
uses a Bregman proximal point method with bound identification and solves
the following problem:

```math
\begin{aligned}
\min_{P\in\mathbb{R}^{m\times n}}\quad & \langle C, P\rangle \\
\text{s.t.}\quad & P\mathbf{1}_n = a, \qquad P^{\top}\mathbf{1}_m = b, \\
& \langle A_l, P\rangle = c_l, \quad l \in \mathcal{E}, \\
& \langle A_l, P\rangle \le c_l, \quad l \in \mathcal{I}, \\
& 0 \le P \le U.
\end{aligned}
```

Here $P$ is the transport plan, $C$ is the cost matrix, and $a$ and $b$ are
the prescribed marginals. The sets $\mathcal{E}$ and $\mathcal{I}$ index
the side constraints, and $U$ gives the entrywise capacities.

## Features

- **Side constraints.** Add linear equalities and inequalities to the
  marginal constraints.
- **Entrywise capacities.** Use a general upper-bound matrix with finite
  bounds, zeros, or uncapped entries.
- **CPU and GPU.** Both backends check accuracy in the original problem
  coordinates.

## Install

The CPU solver has been checked on Linux x86-64, macOS Apple Silicon and
Windows x64 (see the [installation guide](docs/INSTALL.md)). Set up Python and the [platform compiler](docs/INSTALL.md),
then run from the repository root:

```sh
python -m pip install . && python examples/bounded.py
```

The example checks the solution and its accuracy. See the
[installation guide](docs/INSTALL.md) for virtual environments and GPU
setup, or the [user guide](docs/README.md#python-example) for a direct
`solve()` call.

## Citing

Di Hou, Tianyun Tang, and Kim-Chuan Toh. *A Bregman Proximal Point Method
with Bound Identification for Linearly Constrained Optimal Transport*.
arXiv:[2612.15463](https://arxiv.org/abs/2612.15463), 2026.
[Download BibTeX](CITATION.bib)

```bibtex
@misc{hou-tang-toh-bippa,
  author        = {Hou, Di and Tang, Tianyun and Toh, Kim-Chuan},
  title         = {A Bregman Proximal Point Method with Bound Identification
                   for Linearly Constrained Optimal Transport},
  year          = {2026},
  eprint        = {2612.15463},
  archivePrefix = {arXiv},
  primaryClass  = {math.OC},
  url           = {https://arxiv.org/abs/2612.15463}
}
```
