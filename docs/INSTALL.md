# Install BIPPA

Use Python 3.10 or newer. The following CPU environments were checked
from a clean installation with Python 3.12.

| Platform | C++ compiler used in the checks |
|---|---|
| Linux x86-64 | GCC 13.3 |
| macOS Apple Silicon | Apple Clang 17.0 (`g++` from the Xcode Command Line Tools) |
| Windows x64 | MinGW-w64 GCC 15.2 (`g++` on the PowerShell 7 PATH) |

The current package was checked on all three platforms with Python 3.12:
the package is installed with pip, `examples/bounded.py` is run, and five
small problems with known solutions are solved through the CPU API.
The Windows instructions use a native x64 Python installation. The
supported GPU configuration uses
Linux x86-64 and an NVIDIA GPU. WSL 2 has not been tested.

## Install routes

| Route | Command | Also needs | Results |
|---|---|---|---|
| Platform wheel | `python -m pip install bippa_lcot-<version>-py3-none-<platform>.whl` | nothing; uses a C++ compiler when one is found, else the prebuilt libraries in the wheel | prebuilt: may differ in the last bits |
| Source with a compiler | `python -m pip install .` (repository root or sdist) | `g++` (Linux), Xcode `g++` (macOS) or MinGW-w64 `g++` (Windows) | Linux + `g++`: same build as the paper |
| Source with Zig | `python -m pip install ziglang`, then as above | no system compiler | may differ in the last bits |
| conda (draft) | recipe in `conda/meta.yaml`, not yet on conda-forge | `gxx`/`clangxx` from conda-forge, or `ziglang` | as for the compiler used |
| GPU extra | `python -m pip install ".[gpu]"` (CuPy for CUDA 12) | Linux x86-64, NVIDIA GPU | see below |
| Comparison extra | `python -m pip install ".[compare]"` (POT, HiGHS) | | for `python -m bippa.bench` |

The package is not yet on PyPI. Build the Linux wheel with
`python tools/build_prebuilt.py --clean` followed by `python -m build --wheel`;
`ci/wheels.yml` (a draft workflow, active once moved to `.github/workflows/`) builds the wheels for Linux, macOS and Windows.
The sdist contains no prebuilt libraries.

Results from prebuilt libraries or from builds with a compiler other than
`g++` may differ from the paper in the last bits. Reproducing the paper
requires Linux and `g++`. On Linux x86-64 without `g++`, BIPPA also replaces
its x86-64 SIMD kernels, which only `g++` builds, by the kernels used on macOS
and Windows.

## Install from source

Run these commands in the repository root, where `pyproject.toml` is located.

### Linux and macOS

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install . && python examples/bounded.py
```

### Windows x64

In PowerShell 7:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install . && .\.venv\Scripts\python.exe examples\bounded.py
```

The package installs NumPy, SciPy, and Numba automatically. Keep using
the environment's Python for your own scripts. The public `solve()`
interface requires no commercial solver.

## Native C++ compiler selection

On first use, BIPPA tries `g++`, the executable in `CXX` (if set),
`clang++`, and `python -m ziglang c++` on Linux, in that order. On macOS
and Windows, `CXX` (if set) comes before `g++`. A compiler must pass
`--version`. If compilation fails, BIPPA tries the next compiler. A library
built earlier by the default compiler is reused without probing compilers.
Install the optional Zig compiler in the same Python environment with
`python -m pip install ziglang`.

If the compiler attempts fail, BIPPA looks for a matching library under
`bippa/_frozen/prebuilt/<platform-tag>/` when the distribution includes one.
If no library can be loaded, the error includes compiler diagnostics and
installation commands for Linux, macOS, and Windows.

Reproducing the paper requires Linux + `g++` (compiled path). Results from
other compilers or prebuilt libraries may differ in the last bits.

## Enable GPU support on Linux

Install the CuPy package that matches your CUDA runtime. For CUDA 12:

```sh
python -m pip install "cupy-cuda12x[ctk]"
```

The `[ctk]` extra installs the CUDA headers that CuPy needs to compile the
GPU kernels, so no separate CUDA toolkit is required. The GPU extra of this
package, `python -m pip install ".[gpu]"`, installs the same dependency.

CPU is the default. Set `device="gpu"` in calls to `solve()` to use the GPU.

## Check the installation

On Linux and macOS, run the bounded transport example from the repository root.

```sh
python examples/bounded.py
```

On Linux with GPU support installed, use:

```sh
python examples/bounded.py --device gpu
```

The script checks the known solution and the accuracy certificate, and
exits with an error if either check fails. The [user guide](README.md)
describes inputs, options, and the returned residuals. The
[paper reproduction guide](../reproduce/README.md) lists the additional
solver and hardware requirements for the paper comparisons.
