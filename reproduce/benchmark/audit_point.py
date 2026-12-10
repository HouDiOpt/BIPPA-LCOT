"""Evaluate a saved BIPPA plan and its duals against the original problem."""
import argparse
import json
from pathlib import Path

from audit.interface import load_interface
from ours import evaluate

METRICS = (
    "eta_max", "eta_p", "eta_d", "eta_g", "pobj", "dobj",
    "eta_marg", "eta_side", "eta_cap", "min_full_reduced_cost",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("point", type=Path)
    args = parser.parse_args()
    load, _, _, evaluator = load_interface()
    result = evaluate(load(args.input), evaluator, args.point)
    print(json.dumps({key: float(result[key]) if result.get(key) is not None else None
                      for key in METRICS}))


if __name__ == "__main__":
    main()
