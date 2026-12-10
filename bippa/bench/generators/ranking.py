"""Bounded ranking with midpoint diversity thresholds."""

from math import fsum

import numpy as np

from bippa._frozen.vendor.bench.lcot_bench.model import Cost, Instance, Rows


def s5(n):
    """Generate the paper's bounded ranking problem for even n."""
    rng = np.random.default_rng(1)
    scores = rng.random(n)
    diversity = rng.random(n)
    a = np.full(n, 1 / n)
    discount = 1 / np.log2(2 + np.arange(n))
    cost = Cost("outer", dict(f=-discount, g=scores), float(scores.max()))

    order = np.argsort(scores, kind="stable")
    score_gap = float(scores[order[n // 2]] - scores[order[n // 2 - 1]])
    assert score_gap > 0 and np.all(np.diff(discount) < 0)
    high = np.zeros(n, bool)
    high[order[n // 2:]] = True
    upper = 2.0 / n**2
    t_cap = upper * fsum(diversity[high])
    t_max = upper * fsum(np.sort(diversity)[n // 2:])
    threshold = (t_cap + t_max) / 2

    nontrivial = np.arange(n) < n / 20
    # Preserve the signed zeros of the original rowwise right-hand sides.
    rhs = -np.where(nontrivial, 0.3, 0.0) / n
    rhs[nontrivial] = -threshold
    row = Rows("rowwise", dict(V=-diversity[:, None], X=np.zeros((n, 1))), rhs,
               "le", name="rowwise diversity: -P v <= -t")
    return Instance(a, a.copy(), cost, [row], cap_product=2.0)
