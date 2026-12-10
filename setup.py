"""Tag the wheel for one platform when it bundles prebuilt native libraries."""
from pathlib import Path

from setuptools import Distribution, setup

try:
    from setuptools.command.bdist_wheel import bdist_wheel
except ImportError:  # setuptools < 70.1
    from wheel.bdist_wheel import bdist_wheel


PREBUILT = Path(__file__).resolve().parent / "bippa" / "_frozen" / "prebuilt"


def _has_prebuilt():
    return PREBUILT.is_dir() and any(
        path.suffix in {".so", ".dylib", ".dll"} for path in PREBUILT.rglob("*") if path.is_file()
    )


class PlatformDistribution(Distribution):
    """Install into platlib and tag the wheel for this platform."""

    def has_ext_modules(self):
        return _has_prebuilt()


class PlatformWheel(bdist_wheel):
    """The libraries are loaded with ctypes, so any Python 3 on the platform can use them."""

    def get_tag(self):
        python, abi, plat = super().get_tag()
        if not self.root_is_pure:
            python, abi = "py3", "none"
        return python, abi, plat


setup(distclass=PlatformDistribution, cmdclass={"bdist_wheel": PlatformWheel})
