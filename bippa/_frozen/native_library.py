"""Build the public CPU solver's bundled C++ kernels."""
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time


LINUX = sys.platform.startswith("linux")
# The Linux x86-64 SIMD kernels (otfast, simd_p1, gside, simd_gside) are built
# by calling g++ directly. Without g++, use the kernels of the other platforms,
# which load_native can build with another compiler or load prebuilt.
LINUX_X86 = (LINUX and platform.machine().lower() in {"x86_64", "amd64"}
             and shutil.which("g++") is not None)
BUILD_INFO = {}
_PREBUILT_ROOT = Path(__file__).resolve().parent / "prebuilt"
_BUILD_FLAGS = ("-O3", "-std=c++17")
_OPTIONAL_FLAGS = {"-fopenmp-simd", "-march=native", "-mcpu=native", "-mprefer-vector-width=512"}
_INSTALL_HELP = (
    "Install a C++ compiler and retry:\n"
    "  Linux (Debian/Ubuntu): sudo apt install g++\n"
    "  Linux (Fedora): sudo dnf install gcc-c++\n"
    "  macOS: xcode-select --install\n"
    "  Windows (MSYS2 UCRT64): pacman -S mingw-w64-ucrt-x86_64-gcc "
    "(add the MinGW-w64 bin directory to PATH)\n"
    "  Alternatively: python -m pip install ziglang"
)


def _cache_root():
    return Path("/tmp") if LINUX else Path(tempfile.gettempdir())


def _platform_settings(linux_flags):
    if LINUX:
        return os.getuid(), ".so", tuple(linux_flags)
    machine = platform.machine().lower()
    if os.name == "nt":
        # Include the MinGW runtime in the DLL, including winpthreads.
        return machine, ".dll", ("-ffp-contract=off", "-shared", "-static")
    return machine, ".dylib", ("-ffp-contract=off", "-fPIC", "-dynamiclib")


def _compilers(cxx):
    # Linux keeps g++ first, as before (CXX was ignored there); elsewhere CXX
    # keeps its previous priority. CXX is one executable, also with spaces.
    order = ("g++", cxx, "clang++") if LINUX else (cxx, "g++", "clang++")
    for compiler in dict.fromkeys(order):
        if compiler:
            yield (compiler,)
    if importlib.util.find_spec("ziglang") is not None:
        yield (sys.executable, "-m", "ziglang", "c++")


def _key(source_digest, key_length, flags, command, *, legacy, version=""):
    digest = source_digest.copy()
    if legacy:
        if not LINUX:
            digest.update(command[0].encode())
            digest.update(" ".join(flags).encode())
    else:
        executable = shutil.which(command[0]) or command[0]
        identity = (command, executable, version, (*_BUILD_FLAGS, *flags))
        digest.update(b"\0bippa-native\0" + json.dumps(identity).encode())
    return digest.hexdigest()[:key_length]


def _run(command):
    return subprocess.run(
        command, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        encoding="utf-8", errors="replace",
    ).stdout


def _build_and_load(source, library, command, flags):
    if not library.is_file():
        library.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="build-", dir=library.parent) as directory:
            temporary = Path(directory) / library.name
            _run([*command, *_BUILD_FLAGS, *flags, str(source), "-o", str(temporary)])
            try:
                temporary.replace(library)
            except PermissionError:
                # On Windows another process may already have loaded the same DLL.
                if not library.is_file():
                    raise
    return ctypes.CDLL(str(library))


def _unsupported_flags(flags, output):
    # Retry only when the driver explicitly rejects an optional flag.
    diagnostics = re.findall(r"(?im)^.*(?:unsupported|unknown|unrecognized|invalid).*$", output)
    rejected = {
        flag for flag in _OPTIONAL_FLAGS
        if any(all(part in line for part in flag.split("=")) for line in diagnostics)
    }
    return tuple(flag for flag in flags if flag not in rejected)


def load_native(source, cache_prefix, stem, linux_flags, *, key_extra=b"", key_length=16):
    """Load one shared library, trying the available C++ compilers in order."""
    source_digest = hashlib.sha256(source.read_bytes() + key_extra)
    suffix, extension, default_flags = _platform_settings(linux_flags)
    cache = _cache_root() / f"{cache_prefix}-{suffix}"
    cxx = os.environ.get("CXX")
    failures = []

    # Fast path, identical to the previous loader: reuse the default build
    # (g++ on Linux, CXX or g++ elsewhere) without probing any compiler.
    default = ("g++",) if LINUX or not cxx else (cxx,)
    key = _key(source_digest, key_length, default_flags, default, legacy=True)
    library = cache / (f"{stem}-{key}" if stem else key)
    library = library.with_name(library.name + extension)
    if library.is_file():
        loaded = ctypes.CDLL(str(library))
        BUILD_INFO[stem] = {"compiler": default[0], "source": "compiled", "path": str(library)}
        return loaded

    for command in _compilers(cxx):
        compiler = " ".join(command)
        try:
            version = _run([*command, "--version"])
        except (OSError, subprocess.CalledProcessError) as exc:
            failures.append(f"{compiler} --version: {getattr(exc, 'output', None) or exc}")
            continue

        flags = default_flags
        if len(command) > 1:  # Zig spells the native CPU option -mcpu.
            flags = tuple("-mcpu=native" if flag == "-march=native" else flag for flag in flags)
        while True:
            legacy = flags == default_flags and (
                command == ("g++",) or (not LINUX and command == (cxx,))
            )
            key = _key(source_digest, key_length, flags, command, legacy=legacy, version=version)
            name = f"{stem}-{key}" if stem else key
            library = cache / f"{name}{extension}"
            try:
                loaded = _build_and_load(source, library, command, flags)
            except subprocess.CalledProcessError as exc:
                output = exc.output or ""
                failures.append(f"{compiler} build: {exc}\n{output}".rstrip())
                revised_flags = _unsupported_flags(flags, output)
                if command == ("g++",) or revised_flags == flags:
                    break
                flags = revised_flags
            except OSError as exc:
                failures.append(f"{compiler}: {exc}")
                break
            else:
                BUILD_INFO[stem] = {"compiler": compiler, "source": "compiled", "path": str(library)}
                return loaded

    # Use the default g++ key and Python's platform tag so the shipped
    # artifact can be found without a compiler. Keep the separator for an empty stem.
    key = _key(source_digest, key_length, default_flags, ("g++",), legacy=True)
    prebuilt = _PREBUILT_ROOT / sysconfig.get_platform() / f"{stem}-{key}{extension}"
    if prebuilt.is_file():
        try:
            loaded = ctypes.CDLL(str(prebuilt))
        except OSError as exc:
            failures.append(f"Prebuilt library {prebuilt}: {exc}")
        else:
            BUILD_INFO[stem] = {"compiler": None, "source": "prebuilt", "path": str(prebuilt)}
            return loaded
    else:
        failures.append(f"Prebuilt library missing: {prebuilt}")

    details = "\n".join(failures)
    raise RuntimeError(f"Could not load the native library for {source.name}.\n{details}\n{_INSTALL_HELP}")


def root_deadline(deadline):
    """Pass a remaining budget outside Linux, where clock origins can differ."""
    return deadline if LINUX else max(0.0, deadline - time.monotonic())
