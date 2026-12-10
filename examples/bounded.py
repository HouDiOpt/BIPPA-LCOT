"""Run a small product-bounded example with a linear inequality."""
import argparse

from bippa import SideConstraint, solve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    args = parser.parse_args()
    result = solve(
        [[0.0, 2.0], [1.0, 0.0]], [0.4, 0.6], [0.5, 0.5],
        upper_factor=1.8,
        side=(SideConstraint([[1.0, 0.0], [0.0, 0.0]], 0.3, "le"),),
        tol=1e-5, device=args.device,
    )
    print(result.plan)
    print(f"objective={result.objective:.8g}, eta_max={result.eta_max:.3g}")
    print(result.residuals)
    if not result.certified:
        raise SystemExit("The solution did not meet the requested tolerance.")
    if abs(result.objective - 0.4) > 1e-5 or abs(result.plan[0, 0] - 0.3) > 1e-5:
        raise SystemExit("The solution disagrees with the known optimum.")


if __name__ == "__main__":
    main()
