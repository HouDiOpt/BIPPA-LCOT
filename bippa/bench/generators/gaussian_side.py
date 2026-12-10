"""Bounded Gaussian transport with an L1 budget and four random side rows."""

from copy import deepcopy
from math import fsum

import numpy as np

from bippa._frozen.vendor.bench.lcot_bench.literature_instances import exact_probability, p4
from bippa._frozen.vendor.bench.lcot_bench.model import Cost, Rows

# The generation sources consume certified endpoints. These are the
# endpoint pairs (c_min, c_max) from the indexed paper inputs.
_L1_ENDPOINTS = {
    1024: (0.19759259718313346, 0.20052763649513747),
    4096: (0.17827530427186383, 0.18065777577372727),
    16384: (0.18625393355913325, 0.18873958404615945),
}


def _continued_stream(n, problem):
    """Recover the seed-1 stream just after drawing the Gaussian problem."""
    rng = np.random.default_rng(1)
    a, _ = exact_probability(rng.random(n))
    b, _ = exact_probability(rng.random(n))
    means = np.array([[-1.0, 0, 0], [1.0, 0, 0]])
    labels = rng.integers(0, 2, n)
    x = means[labels] + rng.normal(0, 0.5, (n, 3))
    labels = rng.integers(0, 2, n)
    y = means[labels] + rng.normal(0, 0.5, (n, 3))
    assert np.array_equal(a, problem.a) and np.array_equal(b, problem.b)
    assert np.array_equal(x, problem.cost.data["x"])
    assert np.array_equal(y, problem.cost.data["y"])

    probe = deepcopy(rng.bit_generator).random_raw(3)
    raw = np.random.PCG64(1).random_raw(32 * n)
    matches = [int(i) for i in np.flatnonzero(raw[:-2] == probe[0])
               if np.array_equal(raw[i:i + 3], probe)]
    assert len(matches) == 1
    offset, = matches
    bit = np.random.PCG64(1)
    bit.advance(offset)
    assert bit.state["state"] == rng.bit_generator.state["state"]
    return offset, rng


def s7(n):
    """Generate the paper's Gaussian problem at a certified size."""
    if n not in _L1_ENDPOINTS:
        sizes = ", ".join(map(str, _L1_ENDPOINTS))
        raise NotImplementedError(
            f"S7 n={n} is not supported. Certified L1 endpoints are available for n = {sizes}."
        )

    problem = p4(n, n, 1)
    distance = Cost("l1", dict(problem.cost.data))
    distance.scale = max(float(distance.block(start, min(start + 128, n)).max())
                         for start in range(0, n, 128))
    lower, upper = _L1_ENDPOINTS[n]
    problem.rows = [Rows("cost", {"cost": vars(distance)}, np.array([(lower + upper) / 2]),
                         "le", name="normalized L1 budget")]

    offset, rng = _continued_stream(n, problem)
    for k in range(4):
        sense = "le" if k < 3 else "eq"
        name = f"D{k + 1} product RHS" if k < 3 else "E product RHS"
        if n == 1024:
            # The archived dense input uses a single matrix contraction.
            matrix = rng.random((n, n))
            rhs = float(problem.a @ matrix @ problem.b)
            row = Rows("dense", {"M": matrix[None]}, np.array([rhs]), sense, name=name)
        else:
            cost = Cost("uniform_pcg64", dict(m=n, n=n, seed=1, offset=offset + k * n * n))
            parts = []
            for start in range(0, n, 128):
                stop = min(start + 128, n)
                block = rng.random((stop - start, n))
                assert np.array_equal(block, cost.block(start, stop))
                parts.append(float(problem.a[start:stop] @ block @ problem.b))
            row = Rows("cost", {"cost": vars(cost)}, np.array([fsum(parts)]), sense, name=name)
        problem.rows.append(row)
    return problem
