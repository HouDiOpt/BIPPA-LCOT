"""Solve partial transport with a dummy row and a dummy column."""

import numpy as np

from bippa.compat import emd


def partial_plan(a, b, M, s):
    """Transport exactly s units of mass and return the real-to-real plan."""
    a, b, M = (np.asarray(value, dtype=np.float64) for value in (a, b, M))
    mass_a, mass_b = a.sum(), b.sum()
    if not 0 < s < min(mass_a, mass_b):
        raise ValueError("s must be positive and smaller than both total masses")

    a_extended = np.append(a, mass_b - s)
    b_extended = np.append(b, mass_a - s)
    M_extended = np.pad(M, ((0, 1), (0, 1)))
    upper = np.full(M_extended.shape, np.inf)
    upper[-1, -1] = 0.0
    plan, info = emd(a_extended, b_extended, M_extended, upper=upper, log=True)
    if info["status"] != "optimal":
        raise RuntimeError(info["warning"])
    return plan[:-1, :-1]


def example_problem():
    a = np.array([0.3, 0.5, 0.4])
    b = np.array([0.45, 0.55])
    M = np.array([[1.0, 4.0], [3.0, 2.0], [2.5, 5.0]])
    return a, b, M, 0.7


def main():
    a, b, M, s = example_problem()
    plan = partial_plan(a, b, M, s)
    cost = np.sum(plan * M)
    print("BIPPA partial plan")
    print(plan)
    print(f"BIPPA objective = {cost:.10g}")

    try:
        import ot
    except ModuleNotFoundError as exc:
        if exc.name != "ot":
            raise
        print("POT is unavailable. Skipping the POT comparison.")
    else:
        reference = ot.partial.partial_wasserstein(a, b, M, m=s)
        reference_cost = np.sum(reference * M)
        print(f"POT objective = {reference_cost:.10g}")
        np.testing.assert_allclose(cost, reference_cost, rtol=1e-6, atol=0)


if __name__ == "__main__":
    main()
