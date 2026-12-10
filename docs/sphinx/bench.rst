Convenience benchmarks
======================

Use the comparison extra to run BIPPA, POT, and HiGHS on supported models.
The CLI also accepts ``scipy`` for HiGHS dual simplex and ``gurobi``
when the benchmark adapter and a license are available.

.. code-block:: sh

   python -m bippa.bench S4 256 --methods bippa,pot,highs,scipy

The S4 example has side constraints, so the comparison skips POT EMD.
The ``highs`` method uses the benchmark's native PDLP adapter when
``highspy`` is available and falls back to SciPy HiGHS dual simplex when needed.

.. code-block:: python

   from bippa.bench import compare, instance, table

   problem = instance("S4", 256)
   table(compare(problem, methods=("bippa", "highs")))

The table reports the original transport objective, feasibility, and
elapsed time for each method. The wall clock includes solver and model setup,
extraction of the plan, and evaluation. Instance generation takes place
before this clock starts. BIPPA also reports its solver time.

:func:`bippa.bench.families` lists the available families. S1 and S3
require frozen inputs. For archive-backed instances, set
``BIPPA_BENCH_INPUTS`` to the extracted input directory, or extract it under
``reproduce/inputs`` in a source checkout. For an installed wheel, also set
``BIPPA_BENCH_CATALOG`` to the matching release's ``reproduce/benchmark.json``
and keep ``inputs.json`` alongside it for checksum verification. S2, S5 and S7 have modules in
``bippa/bench/generators``. S4 uses the bundled benchmark generator.
S6 uses the reproduction generator in a source checkout. S7 generates
the three sizes listed below using bundled endpoint values.
The bundled Python generators use seed 1. The archived S1 data uses
MATLAB's ``rng(480,'twister')``. To override a bundled generator during
instance generation, set ``BIPPA_BENCH_WU_GENERATOR`` for S2 or
``BIPPA_BENCH_S5_GENERATOR`` for S5.

Sizes are point counts. Use a perfect square for S2 and S3, a multiple of
eight for S4 and S6, and an even size for S5. S1, S3, and S7 are available
at 1024, 4096, and 16384 points. See :doc:`reproduce` for the archived
paper results and benchmark setup.
