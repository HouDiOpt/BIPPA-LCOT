"""Limit the average feature value sent by each source row."""
import numpy as np

from bippa import RowwiseConstraint, solve


if __name__ == "__main__":
    a = np.array([1., 1., 1.])
    b = np.array([.75, .75, .75, .75])
    cost = [[1., 3., 2., 4.], [2., 1., 4., 3.], [4., 2., 3., 1.]]
    V = np.array([0., 1., 2., 3.])[:, None]
    X = np.array([1.6, 1.8, 2.1])[:, None]
    result = solve(
        cost, a, b, upper_factor=2,
        side=(RowwiseConstraint(V, X, np.zeros_like(X), "le"),),
        plan_format="sparse",
    )
    print(result.status, result.objective)
    print(result.plan.toarray())
