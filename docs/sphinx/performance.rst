Performance and accuracy checks
===============================

BIPPA targets transport problems with per-entry capacity bounds and linear
equality or inequality constraints on the plan, and large transport
instances.

Per-call overhead
-----------------

Each call runs the solver in a separate worker process. On Linux a preloaded
fork worker adds about 0.03 s per call (median at ``n=128``). Where the fork
worker is unavailable, a fresh worker starts an interpreter on each call and
adds about 0.5 s.

Objective check
---------------

The table below reports objectives on an S4 instance with ``n=256`` and
rowwise side constraints, obtained with ``python -m bippa.bench S4 256``
from an installed package, together with its plain OT relaxation. POT EMD
applies only to the relaxation. HiGHS runs its PDLP solver through
``highspy``. The BIPPA solve time on the constrained model was 0.13 s.

.. list-table:: Transport objectives
   :header-rows: 1

   * - Solver
     - Constrained S4
     - Plain OT relaxation
   * - BIPPA
     - 0.00838526875
     - 0.00597192228
   * - POT EMD
     - not applicable
     - 0.00597192226
   * - HiGHS PDLP
     - 0.00838526864
     - 0.00597192226

Paper results
-------------

The paper reports CPU and GPU results on all four problem classes. See
:doc:`reproduce` for the tables and the environment.
