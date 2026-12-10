Quickstart
==========

Solve a transport problem with a capacity on the first entry and a constraint
on the total mass on the diagonal.

.. code-block:: python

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
       verbose=0,
   )

   print(result.plan)
   print(result.objective, result.certified, result.eta_max)

The source and target marginals must have positive entries and equal total
mass. The side constraints set the diagonal sum to 0.66 and bound the
top-right entry by 0.15. The rounded plan and objective are

.. code-block:: text

   [[0.28 0.12]
    [0.22 0.38]]
   0.46 True <eta_max>

``result.certified`` indicates that the solve succeeded with a finite
objective and ``result.eta_max <= tol``. The result also gives a termination
status, residuals, duals when available, and solver and wall times. Use
``plan_format="sparse"`` to receive the plan as a SciPy CSR matrix.

Omit ``upper`` and ``side`` for plain optimal transport. For products
of the marginals, ``upper_factor=kappa`` sets capacities to
``kappa * outer(a, b) / sum(a)``. See :doc:`api` for the available
constraint classes and solver options.

Short form
----------

For plain optimal transport, :func:`bippa.emd` takes the marginals and the
cost matrix and returns the plan, and :func:`bippa.emd2` returns the
objective as a Python float.

.. code-block:: python

   from bippa import emd, emd2

   plan = emd(a, b, cost)
   value = emd2(a, b, cost)

Passing ``None`` for a marginal gives uniform weights. Both functions also
accept ``upper=U`` and ``side=(...)``. The plan returned by ``emd`` has the
same array type as the cost matrix (NumPy, PyTorch, CuPy, or JAX). With
``log=True``, both functions also return a dictionary with the duals and the
termination status.
