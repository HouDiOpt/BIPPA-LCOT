import ctypes
from contextlib import nullcontext
import hashlib
import importlib.util
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile

import pytest

from bippa._frozen import native_library as native


FLAGS = ["-march=native", "-fopenmp-simd", "-fno-math-errno", "-fno-trapping-math",
         "-mprefer-vector-width=512", "-fPIC", "-shared"]
PREFIX = "bippa-loader-test"
KEY_EXTRA = b"test-variant"
KEY_LENGTH = 20


def _old_load_native(source, cache_prefix, stem, linux_flags, *, cache_root,
                     key_extra=b"", key_length=16):
    """Previous loader with the cache root redirected for this test."""
    digest = hashlib.sha256(source.read_bytes() + key_extra)
    if native.LINUX:
        cache = cache_root / f"{cache_prefix}-{os.getuid()}"
        extension = ".so"
        flags = linux_flags
        compiler = "g++"
    else:
        cache = cache_root / f"{cache_prefix}-{platform.machine().lower()}"
        compiler = os.environ.get("CXX", "g++")
        digest.update(compiler.encode())
        if os.name == "nt":
            extension = ".dll"
            flags = ["-ffp-contract=off", "-shared", "-static"]
        else:
            extension = ".dylib"
            flags = ["-ffp-contract=off", "-fPIC", "-dynamiclib"]
        digest.update(" ".join(flags).encode())

    key = digest.hexdigest()[:key_length]
    name = f"{stem}-{key}" if stem else key
    library = cache / f"{name}{extension}"
    if not library.is_file():
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="build-", dir=cache) as directory:
            temporary = Path(directory) / library.name
            subprocess.run(
                [compiler, "-O3", "-std=c++17", *flags, str(source), "-o", str(temporary)],
                check=True,
            )
            try:
                temporary.replace(library)
            except PermissionError:
                if not library.is_file():
                    raise
    return ctypes.CDLL(str(library))


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.delenv("CXX", raising=False)
    monkeypatch.setattr(native, "_cache_root", lambda: tmp_path / "cache")
    monkeypatch.setattr(native, "_PREBUILT_ROOT", tmp_path / "prebuilt")
    monkeypatch.setattr(native, "BUILD_INFO", {})
    monkeypatch.setenv("ZIG_GLOBAL_CACHE_DIR", str(tmp_path / "zig-global"))
    monkeypatch.setenv("ZIG_LOCAL_CACHE_DIR", str(tmp_path / "zig-local"))
    return bin_dir


def _source(tmp_path):
    source = tmp_path / "tiny.cpp"
    source.write_text('extern "C" int answer() { return 42; }\n', encoding="utf-8")
    return source


@pytest.mark.parametrize("linux,cxx,stem", [(True, None, "tiny"), (True, None, ""),
                                           (False, None, "tiny"), (False, "custom c++", "tiny")])
def test_legacy_command_and_cache(monkeypatch, tmp_path, isolated, linux, cxx, stem):
    if linux and not hasattr(os, "getuid"):
        pytest.skip("The Linux cache uses the process UID")
    monkeypatch.setattr(native, "LINUX", linux)
    if cxx:
        monkeypatch.setenv("CXX", cxx)
    builds = []
    probes = []

    def run(command, **kwargs):
        assert kwargs["check"]
        if command[-1] == "--version":
            probes.append(command)
            return subprocess.CompletedProcess(command, 0, stdout="test compiler")
        builds.append(command)
        Path(command[-1]).touch()
        return subprocess.CompletedProcess(command, 0, stdout="")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(ctypes, "CDLL", str)
    monkeypatch.setattr(tempfile, "TemporaryDirectory",
                        lambda *, prefix, dir: _build_directory(prefix, dir))
    source = _source(tmp_path)
    options = dict(key_extra=KEY_EXTRA, key_length=KEY_LENGTH)
    old_path = _old_load_native(source, PREFIX, stem, FLAGS, cache_root=native._cache_root(), **options)
    Path(old_path).unlink()

    assert native.load_native(source, PREFIX, stem, FLAGS, **options) == old_path
    assert len(builds) == 2
    assert builds[0] == builds[1]
    assert probes == [[cxx or "g++", "--version"]]
    assert native.BUILD_INFO[stem] == {"compiler": cxx or "g++", "source": "compiled", "path": old_path}
    assert native.load_native(source, PREFIX, stem, FLAGS, **options) == old_path
    assert len(builds) == 2


def _build_directory(prefix, root):
    directory = root / f"{prefix}test"
    directory.mkdir(exist_ok=True)
    return nullcontext(directory)


@pytest.mark.skipif(not native.LINUX, reason="Uses the Linux paper build flags")
@pytest.mark.parametrize("compiler", ["clang++", "ziglang"])
def test_fallback_build(monkeypatch, tmp_path, isolated, compiler):
    tools = ["as", "ld", "ld.lld"]
    if compiler == "clang++":
        if not shutil.which(compiler):
            pytest.skip("clang++ is not installed")
        tools.append(compiler)
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    elif importlib.util.find_spec("ziglang") is None:
        pytest.skip("ziglang is not installed")
    for tool in tools:
        executable = shutil.which(tool)
        if executable:
            (isolated / tool).symlink_to(executable)
    monkeypatch.setenv("PATH", str(isolated))
    assert shutil.which("g++") is None
    source = Path(native.__file__).with_name("side_fast.cpp")
    loaded = native.load_native(source, PREFIX, "side_fast", FLAGS, key_extra=KEY_EXTRA)
    legacy_key = hashlib.sha256(source.read_bytes() + KEY_EXTRA).hexdigest()[:16]
    info = native.BUILD_INFO["side_fast"]
    assert info == {
        "compiler": "clang++" if compiler == "clang++" else f"{sys.executable} -m ziglang c++",
        "source": "compiled",
        "path": loaded._name,
    }
    assert Path(info["path"]).name != f"side_fast-{legacy_key}.so"
    assert Path(info["path"]).is_file()
    assert loaded.rowlse


def test_no_compiler_reports_install_commands(monkeypatch, tmp_path, isolated):
    monkeypatch.setenv("PATH", str(isolated))
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(RuntimeError) as failure:
        native.load_native(_source(tmp_path), PREFIX, "tiny", FLAGS)
    message = str(failure.value)
    for expected in ("g++ --version", "clang++ --version", "sudo apt install g++",
                     "sudo dnf install gcc-c++", "xcode-select --install", "MinGW-w64",
                     "pacman -S mingw-w64-ucrt-x86_64-gcc", "pip install ziglang", "Prebuilt library missing"):
        assert expected in message


@pytest.mark.skipif(not native.LINUX, reason="Builds a Linux shared library for the test")
def test_prebuilt_after_failed_builds(monkeypatch, tmp_path, isolated):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("A host C++ compiler is needed to build the prebuilt fixture")
    source = _source(tmp_path)
    key = hashlib.sha256(source.read_bytes() + KEY_EXTRA).hexdigest()[:KEY_LENGTH]
    prebuilt = native._PREBUILT_ROOT / sysconfig.get_platform() / f"tiny-{key}.so"
    prebuilt.parent.mkdir(parents=True)
    subprocess.run([compiler, "-fPIC", "-shared", str(source), "-o", str(prebuilt)], check=True)
    monkeypatch.setenv("PATH", str(isolated))
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    options = dict(key_extra=KEY_EXTRA, key_length=KEY_LENGTH)
    assert native.load_native(source, PREFIX, "tiny", FLAGS, **options).answer() == 42
    assert native.BUILD_INFO["tiny"] == {"compiler": None, "source": "prebuilt", "path": str(prebuilt)}

    monkeypatch.setenv("CXX", "custom-cxx")
    attempts = []

    def run(command):
        attempts.append(command[0])
        if command[-1] == "--version":
            return "test compiler"
        raise subprocess.CalledProcessError(1, command, output=f"{command[0]} failed to link")

    monkeypatch.setattr(native, "_run", run)
    assert native.load_native(source, PREFIX, "tiny", FLAGS, **options).answer() == 42
    # Linux keeps g++ ahead of CXX, as the previous loader did.
    assert attempts == ["g++", "g++", "custom-cxx", "custom-cxx", "clang++", "clang++"]

    prebuilt.unlink()
    with pytest.raises(RuntimeError) as failure:
        native.load_native(source, PREFIX, "tiny", FLAGS, **options)
    for compiler in ("custom-cxx", "g++", "clang++"):
        assert f"{compiler} failed to link" in str(failure.value)


@pytest.mark.skipif(not (native.LINUX and platform.machine().lower() in {"x86_64", "amd64"}),
                    reason="The direct g++ SIMD kernels exist only on Linux x86-64")
def test_linux_simd_kernels_require_gpp(tmp_path):
    # otfast, simd_p1, gside and simd_gside call g++ directly; without g++ the
    # solver must take the portable kernels, whose libraries load_native provides.
    code = "import native_library; print(native_library.LINUX_X86)"
    frozen = str(Path(native.__file__).parent)
    for path, expected in ((str(tmp_path), "False"), (os.environ.get("PATH", ""), None)):
        env = dict(os.environ, PATH=path, PYTHONPATH=frozen)
        output = subprocess.run([sys.executable, "-c", code], env=env, check=True,
                                capture_output=True, text=True).stdout.strip()
        if expected is None:
            expected = str(shutil.which("g++", path=path) is not None)
        assert output == expected
