"""Optional lightweight ctypes wrapper around ``librocprofiler-sdk-roctx.so``.

Provides :func:`mark` and :func:`range_` context managers so Python code can
annotate regions that show up in rocprofv3 traces (``--marker-trace on``)
without manually hacking ``LD_PRELOAD``/PYTHONPATH.

The wrapper is entirely optional and degrades to no-ops when the roctx
library is not installed, so importing pyrocprof never fails on machines
without ROCm.

Usage::

    from pyrocprof import mark, range_

    with mark("data loaded"):
        ...

    with range_("training step"):
        train()
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

_ROCTX_CANDIDATES = (
    "librocprofiler-sdk-roctx.so",
    "librocprofiler-sdk-roctx.so.1",
    "librocprofiler-sdk-roctx.so.0",
)


class _RoctxLibrary:
    """Lazy loader for the roctx marker library (or a null no-op backend)."""

    def __init__(self) -> None:
        self._lib: ctypes.CDLL | None = None
        self._load_attempted = False
        self._explicit_path: str | None = None

    def configure(self, library_path: str | None) -> None:
        """Optionally point at a specific .so (used by tests)."""
        self._explicit_path = library_path
        self._lib = None
        self._load_attempted = False

    @property
    def available(self) -> bool:
        self._ensure_loaded()
        return self._lib is not None

    def _candidate_paths(self) -> list[Path]:
        paths: list[Path] = []
        env = os.environ.get("ROCCTX_LIBRARY")
        if env:
            paths.append(Path(env))
        if self._explicit_path:
            paths.append(Path(self._explicit_path))
        rocm_path = os.environ.get("ROCM_PATH") or os.environ.get("ROCm_ROOT") or "/opt/rocm"
        for lib_dir in (Path(rocm_path) / "lib", Path(rocm_path) / "lib64"):
            for soname in _ROCTX_CANDIDATES:
                paths.append(lib_dir / soname)
        return paths

    def _ensure_loaded(self) -> None:
        if self._load_attempted:
            return
        self._load_attempted = True
        for candidate in self._candidate_paths():
            if candidate.is_file():
                try:
                    lib = ctypes.CDLL(str(candidate))
                except OSError:
                    continue
                lib.roctxMarkA.argtypes = [ctypes.c_char_p]
                lib.roctxMarkA.restype = None
                lib.roctxRangePushA.argtypes = [ctypes.c_char_p]
                lib.roctxRangePushA.restype = None
                lib.roctxRangePop.argtypes = []
                lib.roctxRangePop.restype = None
                self._lib = lib
                return
        found = ctypes.util.find_library("rocprofiler-sdk-roctx")
        if found:
            try:
                self._lib = ctypes.CDLL(found)
            except OSError:
                self._lib = None

    def mark(self, message: str) -> None:
        self._ensure_loaded()
        if self._lib is not None:
            self._lib.roctxMarkA(message.encode("utf-8"))

    def range_push(self, message: str) -> None:
        self._ensure_loaded()
        if self._lib is not None:
            self._lib.roctxRangePushA(message.encode("utf-8"))

    def range_pop(self) -> None:
        self._ensure_loaded()
        if self._lib is not None:
            self._lib.roctxRangePop()


_backend = _RoctxLibrary()


def is_available() -> bool:
    """True when the roctx marker library was found and loaded."""
    return _backend.available


def configure(library_path: str | None) -> None:
    """Override the roctx library location (None re-enables auto-detection)."""
    _backend.configure(library_path)


@contextmanager
def mark(message: str) -> Iterator[None]:
    """Emit a ROCTx marker around the block (no-op without the roctx library)."""
    _backend.mark(message)
    try:
        yield
    finally:
        pass  # roctxMarkA is an instantaneous point marker; nothing to close


@contextmanager
def range_(message: str) -> Iterator[None]:
    """Push/pop a ROCTx named range around the block (no-op without the library)."""
    _backend.range_push(message)
    try:
        yield
    finally:
        _backend.range_pop()
