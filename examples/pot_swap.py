"""Solve one transport problem with POT and BIPPA."""

import numpy as np

import bippa.compat as bippa
from bippa import SideConstraint


def main():
    a = np.array([0.4, 0.6])
    b = np.array([0.5, 0.5])
    M = np.array([[0.0, 2.0], [1.0, 0.0]])

    try:
        import ot
    except ModuleNotFoundError as exc:
        if exc.name != "ot":
            raise
        print("POT is unavailable. Skipping the POT comparison.")
    else:
        print("POT plan")
        print(ot.emd(a, b, M))

    print("BIPPA plan")
    print(bippa.emd(a, b, M))

    print("BIPPA plan with capacities")
    print(bippa.emd(a, b, M, upper_factor=1.8))

    print("BIPPA plan with capacities and a side constraint")
    side = (SideConstraint([[1.0, 0.0], [0.0, 0.0]], 0.3, "le"),)
    print(bippa.emd(a, b, M, upper_factor=1.8, side=side))


if __name__ == "__main__":
    main()
