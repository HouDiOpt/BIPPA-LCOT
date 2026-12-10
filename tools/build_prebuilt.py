"""Build the prebuilt fallback libraries for the current platform.

The native loader (bippa/_frozen/native_library.py) compiles each C++ kernel
at first use. When no compiler works, it loads
bippa/_frozen/prebuilt/<sysconfig.get_platform()>/<stem>-<key><ext>, where
<key> is the key of the default g++ build. This script finds every library the
loader can request, builds each with portable flags (no -march=native or
-mcpu=native; x86-64 baseline on Linux x86-64) and writes it under that name.

Usage, from any directory:

    python tools/build_prebuilt.py [--cxx COMPILER] [--clean]

The compiler is --cxx, else $CXX, else g++. The script imports the frozen
modules to read their load_native arguments, so NumPy must be installed.
Build the wheel from the source
tree afterwards (pip wheel . or python -m build --wheel); an sdist never
contains these files.
"""
import argparse
import ast
import ctypes
import hashlib
import importlib
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile


ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "bippa" / "_frozen"
PREBUILT = FROZEN / "prebuilt"
NATIVE_FLAGS = {"-march=native", "-mcpu=native"}
# (module, function) pairs that call load_native once each.
LOADERS = (
    ("cpu_roots", "build"),
    ("qform", "_lib"),
    ("side_fast", "_lib"),
    ("side_fast", "_libn"),
    ("engine_cap", "_cpu_kernels"),
    ("engine_unbounded", "_cpu_kernels"),
)


class _Captured(Exception):
    pass


def _call_sites():
    """Count load_native(...) calls in the frozen sources."""
    count = 0
    for path in sorted(FROZEN.rglob("*.py")):
        if path.name == "native_library.py" or PREBUILT in path.parents:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call):
                func = node.func
                name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
                if name == "load_native":
                    count += 1
    return count


def requests():
    """Record the arguments of every load_native call without building anything."""
    sys.path.insert(0, str(FROZEN))
    import native_library

    calls = []

    def record(source, cache_prefix, stem, linux_flags, *, key_extra=b"", key_length=16):
        calls.append({"source": Path(source), "cache_prefix": cache_prefix, "stem": stem,
                      "linux_flags": tuple(linux_flags), "key_extra": key_extra,
                      "key_length": key_length})
        raise _Captured

    original = native_library.load_native
    native_library.load_native = record
    try:
        for module, function in LOADERS:
            try:
                getattr(importlib.import_module(module), function)()
            except _Captured:
                pass
            else:
                raise RuntimeError(f"{module}.{function} did not call load_native")
    finally:
        native_library.load_native = original
    sites = _call_sites()
    if sites != len(calls):
        raise RuntimeError(f"Found {sites} load_native call sites but {len(calls)} known loaders; "
                           "update LOADERS in tools/build_prebuilt.py")
    return native_library, calls


def portable_flags(native_library, default_flags):
    flags = [flag for flag in default_flags if flag not in NATIVE_FLAGS]
    if native_library.LINUX:
        if native_library.LINUX_X86:
            flags += ["-march=x86-64", "-mtune=generic"]
        # Do not depend on the user's libstdc++ / libgcc versions.
        flags += ["-static-libstdc++", "-static-libgcc"]
    return flags


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cxx", default=os.environ.get("CXX") or "g++",
                        help="C++ compiler command (default: $CXX, else g++)")
    parser.add_argument("--clean", action="store_true",
                        help="remove existing prebuilt libraries for every platform first")
    args = parser.parse_args(argv)

    native_library, calls = requests()
    compiler = shlex.split(args.cxx) if os.name != "nt" else [args.cxx]
    if shutil.which(compiler[0]) is None:
        raise SystemExit(f"Compiler not found: {args.cxx}")
    if args.clean and PREBUILT.exists():
        shutil.rmtree(PREBUILT)
    target = PREBUILT / sysconfig.get_platform()
    target.mkdir(parents=True, exist_ok=True)
    version = subprocess.run([*compiler, "--version"], check=True, capture_output=True,
                             text=True).stdout.splitlines()[0]
    print(f"Platform {sysconfig.get_platform()} ({platform.machine()}), compiler {version}")

    for call in calls:
        source_digest = hashlib.sha256(call["source"].read_bytes() + call["key_extra"])
        _, extension, default_flags = native_library._platform_settings(call["linux_flags"])
        # The name the loader's prebuilt lookup expects (default g++ key).
        key = native_library._key(source_digest, call["key_length"], default_flags, ("g++",),
                                  legacy=True)
        library = target / f"{call['stem']}-{key}{extension}"
        flags = portable_flags(native_library, default_flags)
        with tempfile.TemporaryDirectory(prefix="build-", dir=target) as directory:
            temporary = Path(directory) / library.name
            command = [*compiler, *native_library._BUILD_FLAGS, *flags, str(call["source"]),
                       "-o", str(temporary)]
            subprocess.run(command, check=True)
            temporary.replace(library)
        ctypes.CDLL(str(library))  # Fail here, not at the user's site, if it cannot load.
        print(f"  {library.relative_to(ROOT)}  <- {call['source'].name} {' '.join(flags)}")
    print(f"Built {len(calls)} libraries in {target}")


if __name__ == "__main__":
    main()
