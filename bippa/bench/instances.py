"""Translate the paper's portable inputs into public solver arguments."""

from hashlib import sha256
from io import BytesIO
import json
from math import isqrt
from numbers import Integral
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from scipy import sparse

from bippa import LowRankConstraint, RowwiseConstraint, SideConstraint
from bippa._frozen.vendor.bench.lcot_bench import literature_instances, model
from .generators.gaussian_side import s7
from .generators.ranking import s5
from .generators.wu_grid import wu_grid

_ROOT = Path(__file__).resolve().parents[2]
_REPRODUCE = _ROOT / "reproduce"
_VENDOR = _ROOT / "bippa" / "_frozen" / "vendor" / "bench"
_FAMILIES = {
    "S1": "Gaussian-mixture transport with product capacity bounds",
    "S2": "Squared-distance transport on a square grid with product capacity bounds",
    "S3": "DOTmark Pareto transport with a squared-distance budget",
    "S4": "Balanced allocation with rowwise equalities",
    "S5": "Bounded stochastic ranking with midpoint diversity thresholds",
    "S6": "Bounded balanced allocation with rowwise equalities",
    "S7": "Bounded Gaussian transport with four global inequalities and one global equality",
}


def families():
    """Return a mapping from paper family names to their descriptions."""
    return dict(_FAMILIES)


def _dimensions(family, n, m=None):
    family = family.upper()
    if family not in _FAMILIES:
        raise ValueError(f"Unknown paper family {family!r}")
    m = n if m is None else m
    if any(isinstance(size, bool) or not isinstance(size, Integral) or size < 2
           for size in (m, n)):
        raise ValueError("Dimensions must be integers of at least two")
    if family != "S1" and m != n:
        raise ValueError(f"{family} requires square nominal dimensions")
    if family in ("S2", "S3") and isqrt(n)**2 != n:
        raise ValueError(f"{family} requires n=L² for an integer grid side L")
    if family in ("S4", "S6") and n % 8:
        raise ValueError(f"{family} requires n divisible by eight")
    if family == "S5" and n % 2:
        raise ValueError("S5 requires even n")
    return family, int(n), int(m)


# Archived inputs whose benchmark cells are omitted from the rendered results.
_ADDITIONAL_ARCHIVED_INPUTS = {
    ('S1', 1024): "f18b96fa1bd1e3ed2e5382bbb54f75db2aad6e7a0df21d2a5e03887cae049aa7",
    ('S2', 1024): "1060ed99e3a8d28b7b5dd58a543254a49511fb7c2426f602636a326cf6bbd30d",
    ('S3', 1024): "988ea229eff02d0d133382a144f021e76c397f9f9fd42ff98f1e55fe2812e3f0",
    ('S4', 1024): "4f5f1bfc3637573a00cf4b374a8f53af8311f9f2f6845f9a26c6f8fcedbd4ff8",
    ('S6', 1024): "b78f123d5c4149e68d449a1476d937b7be4b2b758fa8ac64ef30a961ce1e7a8d",
    ('S7', 1024): "5b4e618380faeb8816b1d0ff39377c1c4c7f1a67eee0bfed5171f49712136f7a",
}


def _catalog():
    override = os.environ.get("BIPPA_BENCH_CATALOG")
    if override:
        path = Path(override).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"BIPPA_BENCH_CATALOG does not exist: {path}")
        return path
    path = _REPRODUCE / "benchmark.json"
    return path if path.is_file() else None


def _archived(family, n):
    catalog = _catalog()
    if catalog is None:
        return None
    cells = json.loads(catalog.read_text())
    keys = {cell["input_sha256"] for cell in cells
            if cell["family"] == family and cell["n"] == n}
    if not keys:
        digest = _ADDITIONAL_ARCHIVED_INPUTS.get((family, n))
        if digest is None:
            return None
        keys.add(digest)
    if len(keys) != 1:
        raise ValueError(f"Several frozen inputs are indexed for {family} n={n}")
    key = keys.pop()
    index = json.loads((catalog.with_name("inputs.json")).read_text())
    root = Path(os.environ.get("BIPPA_BENCH_INPUTS", catalog.parent / "inputs")).expanduser()
    return root / key / "lcot", index[key]


def _load(directory, expected=None):
    """Read the portable schema, including the archived cap-plus-side extension."""
    manifest = (directory / "manifest.json").read_bytes()
    archive = directory / "arrays.npz"
    info = json.loads(manifest)
    if info["schema"] != "lcot-bench-v1" or info["transport_order"] != "C":
        raise ValueError(f"Unsupported input schema in {directory}")
    array_hash = sha256(archive.read_bytes()).hexdigest()
    if array_hash != info["arrays_sha256"] or (expected is not None and (
            array_hash != expected["arrays.npz"]["sha256"]
            or sha256(manifest).hexdigest() != expected["manifest.json"]["sha256"])):
        raise ValueError(f"Checksum mismatch in {directory}")

    with np.load(archive, allow_pickle=False) as arrays:
        def unpack(value):
            if isinstance(value, dict):
                if value.keys() == {"array"}:
                    return arrays[value["array"]]
                if value.keys() == {"csr"}:
                    data, indices, pointers, shape = map(unpack, value["csr"])
                    return sparse.csr_matrix((data, indices, pointers), shape=shape)
                return {key: unpack(item) for key, item in value.items()}
            if isinstance(value, list):
                return [unpack(item) for item in value]
            return value

        state = unpack(info["state"])
    state["cost"] = model.Cost(**state["cost"])
    state["rows"] = [model.Rows(**row) for row in state["rows"]]
    return model.Instance(**state)


def _script(name):
    if name not in os.environ:
        raise FileNotFoundError(f"Set {name} to a generator script or use the frozen inputs")
    path = Path(os.environ[name]).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Set {name} to a generator script (missing {path})")
    return path


def _run_generator(script, code, *arguments):
    # Isolate the generator's imports and file writes in a child process.
    runner = """
import importlib.util
from pathlib import Path
import sys
script, out, bench = map(Path, sys.argv[1:4])
sys.path.insert(0, str(script.parent))
spec = importlib.util.spec_from_file_location(script.stem, script)
source = importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)
args = sys.argv[4:]
"""
    with TemporaryDirectory(prefix="bippa-input-") as scratch:
        out = Path(scratch)
        process = subprocess.run(
            [sys.executable, "-B", "-c", runner + code, str(script), str(out),
             str(_VENDOR), *map(str, arguments)],
            env={**os.environ, "LCOT_BENCH_ROOT": str(_VENDOR)},
            capture_output=True, text=True, check=False,
        )
        if process.returncode:
            raise RuntimeError(f"{script.name} failed: {process.stderr.strip()}")
        return _load(out / "input")


def _wu_grid(n):
    if "BIPPA_BENCH_WU_GENERATOR" not in os.environ:
        return wu_grid(isqrt(n))
    script = _script("BIPPA_BENCH_WU_GENERATOR")
    return _run_generator(script, """
source.save(source.wu_grid(int(args[0]), 1), out / "input")
""", isqrt(n))


def _s5(n):
    if "BIPPA_BENCH_S5_GENERATOR" not in os.environ:
        return s5(n)
    script = _script("BIPPA_BENCH_S5_GENERATOR")
    return _run_generator(script, """
source.R = out
n = int(args[0])
source.make(n)
(out / "instances" / source.name(n)).rename(out / "input")
""", n)


def _matrix(cost, shape):
    result = np.empty(shape, dtype=float)
    for start in range(0, shape[0], 128):
        stop = min(start + 128, shape[0])
        result[start:stop] = cost.block(start, stop)
    return result


def _dotmark(side):
    source = os.environ.get("BIPPA_BENCH_DOTMARK")
    if not source:
        return None
    root = Path(source).expanduser()
    paths = [root / "GRFmoderate" / f"data{side}_{image}.csv" for image in (1001, 1002)]
    if all(path.is_file() for path in paths):
        return literature_instances.dotmark_pair(root, side)
    return None


# These families cannot be regenerated from bundled code. The paper's S1 data
# came from the iEPPA MATLAB script (rng(480,'twister')). The S3
# right-hand side came from certified endpoint solves with fallback image pairs.
_ARCHIVE_ONLY = {
    "S1": "the paper generated it in MATLAB (iEPPA run_cot_2d.m, rng(480,'twister'))",
    "S3": "the paper derived its right-hand side from certified endpoint solves",
}


def _paper_sizes(family):
    catalog = _catalog()
    if catalog is None:
        return []
    sizes = {cell["n"] for cell in json.loads(catalog.read_text()) if cell["family"] == family}
    sizes.update(n for name, n in _ADDITIONAL_ARCHIVED_INPUTS if name == family)
    return sorted(sizes)


def _unsupported(family, n, m):
    sizes = ", ".join(map(str, _paper_sizes(family))) or "see reproduce/benchmark.json"
    shape = f"n={n}" if m == n else f"m={m}, n={n}"
    return NotImplementedError(
        f"{family} {shape} is not supported: {_ARCHIVE_ONLY[family]}, which this utility"
        f" does not reproduce. Use a paper size (square, n = {sizes}) with the frozen"
        " input archive (BIPPA_BENCH_INPUTS and, for an installed wheel, BIPPA_BENCH_CATALOG)."
    )


def _generated(family, n, m):
    if family in _ARCHIVE_ONLY:
        raise _unsupported(family, n, m)
    if family == "S2":
        return _wu_grid(n)
    if family == "S5":
        return _s5(n)
    if family == "S7":
        return s7(n)
    if family == "S6":
        return _run_generator(_REPRODUCE / "benchmark" / "audit" / "compat35.py", """
from lcot_bench.model import save
save(source.s6(int(args[0])), out / "input")
""", n)
    return literature_instances.p3(n, 1, False)


def _public_rows(pb):
    for row in pb.rows:
        if row.kind == "rowwise":
            yield RowwiseConstraint(row.data["V"], row.data["X"],
                                    row.rhs.reshape(row.data["X"].shape), row.sense)
        elif row.kind == "factored":
            yield LowRankConstraint(row.data["f"], row.data["g"], row.rhs, row.sense)
        elif row.kind == "cost":
            yield SideConstraint(_matrix(model.Cost(**row.data["cost"]), pb.shape),
                                 float(row.rhs[0]), row.sense)
        elif row.kind in ("dense", "sparse"):
            for coefficients, rhs in zip(
                    (row.data["M"][i].reshape(pb.shape) for i in range(len(row.rhs))),
                    row.rhs):
                yield SideConstraint(coefficients, float(rhs), row.sense)
        else:
            raise ValueError(f"Unsupported paper side-row kind {row.kind!r}")


def instance(family, n, m=None):
    """Return keyword arguments for bippa.solve using the paper's generation rule."""
    family, n, m = _dimensions(family, n, m)
    archived = _archived(family, n) if m == n else None
    if archived is not None and archived[0].is_dir():
        pb = _load(*archived)
    elif archived is not None and family in _ARCHIVE_ONLY:
        raise FileNotFoundError(f"Set BIPPA_BENCH_INPUTS to the frozen input archive (missing {archived[0]})")
    else:
        pb = _generated(family, n, m)
    inst = dict(cost=_matrix(pb.cost, pb.shape), a=pb.a, b=pb.b, side=tuple(_public_rows(pb)))
    if pb.cap_product:
        inst["upper_factor"] = pb.cap_product
    elif pb.cap_u.size:
        upper = np.full(pb.shape, np.inf)
        upper[pb.cap_i, pb.cap_j] = pb.cap_u
        inst["upper"] = upper
    return inst


def _array_signature(pb):
    """Compact model state after removing provenance, labels and audit metadata."""
    def cost_state(cost):
        return cost.kind, cost.scale, cost.data

    def row_data(row):
        if row.kind == "cost":
            return cost_state(model.Cost(**row.data["cost"]))
        return row.data

    return (pb.a, pb.b, pb.cap_product, pb.cap_i, pb.cap_j, pb.cap_u,
            cost_state(pb.cost),
            [(row.kind, row.sense, row.rhs, row_data(row)) for row in pb.rows])


def _check_replay(expected, actual):
    if isinstance(expected, np.ndarray):
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            raise ValueError("Regenerated array shape or dtype differs from the frozen input")
        np.testing.assert_allclose(actual, expected, rtol=5e-15, atol=0)
    elif isinstance(expected, dict):
        if expected.keys() != actual.keys():
            raise ValueError("Regenerated operator keys differ from the frozen input")
        for key in expected:
            _check_replay(expected[key], actual[key])
    elif isinstance(expected, (tuple, list)):
        for left, right in zip(expected, actual, strict=True):
            _check_replay(left, right)
    elif expected != actual:
        if not (isinstance(expected, float) and isinstance(actual, float)
                and np.isclose(actual, expected, rtol=5e-15, atol=0)):
            raise ValueError(f"Regenerated value {actual!r} differs from {expected!r}")


def _replay_arrays(directory, generated):
    manifest = (directory / "manifest.json").read_bytes()
    info = json.loads(manifest)
    with np.load(directory / "arrays.npz", allow_pickle=False) as source:
        arrays = {key: source[key] for key in source.files}

    def replace_arrays(packed, value):
        if isinstance(packed, dict):
            if packed.keys() == {"array"}:
                arrays[packed["array"]] = value
            else:
                for key, item in packed.items():
                    replace_arrays(item, value[key])

    if generated is not None:
        state = info["state"]
        for key in ("a", "b", "cap_i", "cap_j", "cap_u"):
            replace_arrays(state[key], getattr(generated, key))
        replace_arrays(state["cost"]["data"], generated.cost.data)
        for packed, row in zip(state["rows"], generated.rows, strict=True):
            replace_arrays(packed["rhs"], row.rhs)
            replace_arrays(packed["data"], row.data)
    # ZIP headers can differ across NumPy releases. Keep the original container
    # only after checking that each regenerated NPY payload is byte-identical.
    with ZipFile(directory / "arrays.npz") as source:
        for name, array in arrays.items():
            payload = BytesIO()
            np.lib.format.write_array(payload, array, allow_pickle=False)
            if payload.getbuffer() != source.read(f"{name}.npy"):
                stream = BytesIO()
                np.savez_compressed(stream, **arrays)
                arrays_hash = sha256(stream.getbuffer()).hexdigest()
                break
        else:
            arrays_hash = info["arrays_sha256"]
    manifest = manifest.replace(info["arrays_sha256"].encode(), arrays_hash.encode(), 1)
    manifest_hash = sha256(manifest).hexdigest()
    return sha256(f"arrays.npz {arrays_hash}\nmanifest.json {manifest_hash}\n".encode()).hexdigest()


def paper_input_digest(family, n):
    """Rebuild the portable file digest of the archived input at a catalog size."""
    family, n, m = _dimensions(family, n)
    archived = _archived(family, n)
    if archived is None:
        raise ValueError(f"No paper input indexed for {family} n={n}")
    directory, expected = archived
    frozen = _load(directory, expected)
    if family == "S1":
        # No Python generator reproduces the MATLAB data; rebuild the archive only.
        generated = None
    elif family == "S3":
        # Replay the paper's frozen endpoints. If the original CSVs are
        # unavailable, this verifies and rebuilds only the archive.
        base = _dotmark(isqrt(n))
        generated = (literature_instances.pareto(base, frozen.manifest["t_min_squared"],
                                                 frozen.manifest["t_max_squared"])
                     if base is not None else None)
    elif family == "S7" and "BIPPA_BENCH_S7_GENERATOR" in os.environ:
        generated = _run_generator(_script("BIPPA_BENCH_S7_GENERATOR"), """
n, directory = int(args[0]), Path(args[1])
source.F = out
pb = source.load(directory)
source.replay("S7", n, pb, directory)
source.save(pb, out / "input")
""", n, directory.resolve())
    else:
        generated = _generated(family, n, m)
    if generated is not None:
        _check_replay(_array_signature(frozen), _array_signature(generated))
    return _replay_arrays(directory, generated)
