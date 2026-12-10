"""Original-coordinate evaluator and full LP assembly used for the paper."""
from functools import lru_cache
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


@lru_cache(maxsize=1)
def load_interface():
    import compat35
    import stage2.lp as lp
    from lcot_bench.model import load

    compat35.install_lp()
    return load, lp.assemble, lp.decode, compat35.evaluate


def assemble_full(problem, assembler, memory_limit):
    model = assembler(problem, limit=int(memory_limit), density=True)
    if len(model["c"]) != problem.shape[0] * problem.shape[1]:
        raise ValueError("Expected every transport variable in the original LP")
    model["A"] = model["A"].tocsr()
    return model
