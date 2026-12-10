"""Command-line entry point for the LCOT convenience benchmark."""

import argparse

from . import compare, families, instance, table
from .compare import METHODS


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", type=str.upper, choices=families())
    parser.add_argument("n", type=int, help="point count (L² for square-grid families)")
    parser.add_argument("--methods", default=",".join(METHODS), help="comma-separated solver names")
    parser.add_argument("--tol", type=float, default=1e-8)
    parser.add_argument("--time-limit", type=float, default=600)
    args = parser.parse_args(argv)
    try:
        methods = tuple(part.strip() for part in args.methods.split(","))
        problem = instance(args.family, args.n)
        rows = compare(problem, methods=methods, tol=args.tol, time_limit=args.time_limit)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    table(rows)
    return int(all(row["status"] in ("error", "skipped") for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
