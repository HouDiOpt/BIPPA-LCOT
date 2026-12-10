Reproduce the paper results
===========================

Use the ``v1.0.0`` tag for the paper results. The archived records let
you rebuild the paper tables and figures without running the solvers.
From the repository root at that tag, with NumPy, Matplotlib and
``pdflatex`` (including TikZ and the ``standalone`` class) installed,
run

.. code-block:: sh

   python reproduce/render_paper.py --output out/paper

To rerun a cell, extract the frozen input archive and verify it first.
The following commands check the input files and rerun the BIPPA result
for S1 at tier M on CPU.

.. code-block:: sh

   python reproduce/rerun.py --inputs /path/to/inputs --verify-inputs
   python reproduce/rerun.py --inputs /path/to/inputs \
       --cell bippa_cpu_S1_4096_M --output out/table3-b1-m

The run summary is in ``out/table3-b1-m/summary.jsonl``. The cell
directory contains ``result.json``. Use ``--list`` to browse the
catalog. Pass ``--strict`` to exit with a nonzero status if any rerun status
differs from its archived status. The runner uses the recorded accuracy tier, solver settings,
and input. Reproducing solver runs requires the Linux ``g++`` build
and the benchmark dependencies for the chosen cells.

See the :download:`reproduction guide <../../reproduce/README.md>` for the
run index, dependencies, and licensing requirements. The
:download:`detailed results <../../results/detailed_results.pdf>` contain
the complete comparison tables.
