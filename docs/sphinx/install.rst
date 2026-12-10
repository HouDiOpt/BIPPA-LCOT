Installation
============

BIPPA requires Python 3.10 or later. CPU installation has been checked on
Linux x86-64, macOS Apple Silicon, and Windows x64 with Python 3.12.

From source
-----------

On Linux or macOS, run these commands in the repository root.

.. code-block:: sh

   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install .
   python examples/bounded.py

On Windows x64, use native x64 Python and put MinGW-w64 ``g++`` on the
PowerShell PATH.

.. code-block:: powershell

   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install .
   .\.venv\Scripts\python.exe examples\bounded.py

The example checks the known solution and its accuracy certificate. The
package installs NumPy, SciPy, and Numba. The CPU solver needs no commercial
solver.

Native libraries
----------------

On Linux, BIPPA tries ``g++``, the compiler named by ``CXX`` if set,
``clang++``, then ``python -m ziglang c++``. On macOS and Windows,
``CXX`` is tried before ``g++``. Install the optional Zig compiler with
``python -m pip install ziglang`` in the same Python environment.

Install a platform wheel with
``python -m pip install bippa_lcot-<version>-py3-none-<platform>.whl``.
When the compiler attempts fail, BIPPA looks for a matching prebuilt library
in the wheel. Source distributions need a compiler. Use Linux with
``g++`` for paper reproduction. Results from other compilers or prebuilt
libraries can differ in the last bits.

Optional dependencies
---------------------

* ``python -m pip install ".[gpu]"`` adds CuPy for CUDA 12 on Linux x86-64
  with an NVIDIA GPU. Set ``device="gpu"`` when solving.
* ``python -m pip install ".[compare]"`` adds POT and HiGHS for
  :doc:`convenience benchmarks <bench>`.
* ``python -m pip install ".[all]"`` installs both extras.
