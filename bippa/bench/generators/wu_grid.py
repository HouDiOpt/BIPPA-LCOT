"""Grid capacity transport from Wu et al., Section 3.5."""

import numpy as np

from bippa._frozen.vendor.bench.lcot_bench.generators import base
from bippa._frozen.vendor.bench.lcot_bench.literature_instances import exact_probability
from bippa._frozen.vendor.bench.lcot_bench.model import Cost


def wu_grid(side, seed=1):
    """Draw the marginals on the unit square and set U = 2 a bᵀ."""
    if side < 2:
        raise ValueError("Grid side must be at least two")
    rng = np.random.default_rng(seed)
    a, a_normalization = exact_probability(rng.random(side * side))
    b, b_normalization = exact_probability(rng.random(side * side))
    coordinates = np.indices((side, side)).reshape(2, -1).T.astype(float) / (side - 1)
    problem = base(
        a, b, Cost("sqeuclidean", dict(x=coordinates, y=coordinates.copy())), seed, "G2",
        family="S2", instance_id=f"S2_Wu_grid{side}_seed{seed}", L=side,
        source="https://arxiv.org/html/2212.00354v1#S3.SS5",
        spacing=1 / (side - 1), grid_order="C: (i1,i2), i2 fastest",
        mass_normalization=dict(source=a_normalization, target=b_normalization),
    )
    problem.cap_product = 2.0
    return problem.validate()
