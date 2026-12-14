"""ROCm environment and capability detection.

All functions are safe to call on machines *without* ROCm installed: they
report what is missing instead of raising, so ``pyrocprof doctor`` can give a
complete picture in one pass.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import glob
import os
import platform
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .errors import Rocprofv3NotFoundError

DEFAULT_ROCM_ROOT = Path("/opt/rocm")
VERSION_FILE = Path("/opt/rocm/.info/version")
KFD_DEVICE = Path("/dev/kfd")
KFD_TOPOLOGY = Path("/sys/class/kfd/kfd/topology/nodes")

#: Candidate soname suffixes for the rocprofiler-sdk shared library, newest first.
_SDK_SONAME_CANDIDATES = (
    "librocprofiler-sdk.so",
    "librocprofiler-sdk.so.1",
    "librocprofiler-sdk.so.0",
)


@dataclass(frozen=True)
class GpuInfo:
    """A single KFD agent (GPU or CPU) visible to the ROCm runtime."""

    node_id: int
    name: str
    marketing_name: str = ""

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        if self.marketing_name and self.marketing_name != self.name:
            return f"Agent-{self.node_id}: {self.name} ({self.marketing_name})"
        return f"Agent-{self.node_id}: {self.name}"


@dataclass(frozen=True)
class EnvironmentReport:
    """Result of :func:`detect_environment`."""

    rocm_root: Path | None
    rocm_version: str | None
    rocprofv3_path: str | None
    sdk_library_path: str | None
    kfd_available: bool
    gpus: tuple[GpuInfo, ...] = field(default_factory=tuple)
    python_version: str = platform.python_version()

    @property
    def rocm_present(self) -> bool:
        return self.rocm_version is not None

    @property
    def rocprofv3_present(self) -> bool:
        return self.rocprofv3_path is not None

    @property
    def gpu_count(self) -> int:
        return len(self.gpus)

    def render(self) -> str:
        """Human-readable multi-line report (used by ``pyrocprof doctor``)."""
        lines = [
            "pyrocprof environment report",
            "=" * 32,
            f"python:          {self.python_version}",
            f"platform:        {platform.system()} {platform.machine()}",
            f"rocmm root:      {self.rocm_root if self.rocm_root else 'not found'}",
            f"rocm version:    {self.rocm_version or 'NOT FOUND'}",
            f"rocprofv3:       {self.rocprofv3_path or 'NOT FOUND'}",
            f"sdk library:     {self.sdk_library_path or 'NOT FOUND'}",
            f"/dev/kfd:        {'present' if self.kfd_available else 'MISSING'}",
            f"gpu agents:      {self.gpu_count}",
        ]
        for gpu in self.gpus:
            lines.append(f"  - {gpu}")
        return "\n".join(lines)


#: Type for the injectable ``which`` callable: takes a program name, returns a path or None.
_WhichFn = Callable[..., object]


def find_rocprofv3(
    rocm_root: Path | None = None,
    *,
    path: object | None = None,
    which: _WhichFn | None = None,
) -> str | None:
    """Locate the ``rocprofv3`` binary.

    Search order: ``ROCPROFV3`` env var, ``<rocm_root>/bin/rocprofv3``,
    ``PATH``. ``path``/``which`` are injectable for tests.
    """
    which_fn: _WhichFn = which if which is not None else shutil.which
    env = os.environ.get("ROCPROFV3")
    if env:
        try:
            candidate = Path(env)
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
        except (OSError, ValueError):
            pass

    root = rocm_root or _default_rocm_root()
    if root is not None:
        candidate = root / "bin" / "rocprofv3"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)

    try:
        found = which_fn("rocprofv3", path=path)
    except TypeError:
        # Injected test doubles may not accept the path keyword.
        found = which_fn("rocprofv3")
    return str(found) if found else None


def find_librocprofiler_sdk(
    rocm_root: Path | None = None,
    *,
    search_dirs: tuple[Path, ...] | None = None,
) -> str | None:
    """Locate ``librocprofiler-sdk.so*`` without loading it.

    Checks ``<rocm_root>/lib``, the standard ``/opt/rocm/lib`` location and
    the ctypes loader search path. Returns the first existing path or None.
    """
    candidates: list[Path] = []
    roots: list[Path] = []
    if rocm_root is not None:
        roots.append(rocm_root)
    else:
        default = _default_rocm_root()
        if default is not None:
            roots.append(default)
    if search_dirs is not None:
        roots.extend(search_dirs)

    for root in roots:
        for lib_dir in (root / "lib", root / "lib64"):
            for soname in _SDK_SONAME_CANDIDATES:
                candidates.append(lib_dir / soname)
        # Also pick up versioned variants like librocprofiler-sdk.so.1.2.3
        candidates.extend(
            Path(p) for p in sorted(glob.glob(str(root / "lib" / "librocprofiler-sdk.so*")))
        )

    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)

    found = ctypes.util.find_library("rocprofiler-sdk")
    return found


def get_rocm_version(
    rocm_root: Path | None = None, *, version_file: Path | None = None
) -> str | None:
    """Read the ROCm version from ``<root>/.info/version`` (e.g. ``7.1.1``)."""
    vf = version_file or (DEFAULT_ROCM_ROOT / ".info" / "version")
    root = rocm_root or DEFAULT_ROCM_ROOT
    if version_file is None and rocm_root is not None:
        vf = root / ".info" / "version"
    try:
        text = vf.read_text(encoding="utf-8")
    except OSError:
        return None
    version = text.strip()
    return version or None


def list_gpus(*, topology_dir: Path | None = None) -> tuple[GpuInfo, ...]:
    """Enumerate KFD agents from sysfs topology (no GPU work, pure file reads).

    Reads ``gfx_target_version`` and ``max_engine_clock``-style properties from
    ``/sys/class/kfd/kfd/topology/nodes/*/properties``. Only entries whose
    properties file is non-empty are real agents.
    """
    topo = topology_dir or KFD_TOPOLOGY
    try:
        node_dirs = sorted(topo.iterdir(), key=lambda p: _node_sort_key(p.name))
    except OSError:
        return ()

    gpus: list[GpuInfo] = []
    for node in node_dirs:
        props = node / "properties"
        try:
            text = props.read_text(encoding="utf-8")
        except OSError:
            continue
        if not text.strip():
            continue  # empty properties file => not an online agent
        info = _parse_topology_properties(text)
        try:
            node_id = int(node.name)
        except ValueError:
            node_id = -1
        gpus.append(
            GpuInfo(
                node_id=node_id,
                name=info.get("marketing_name") or info.get("gfx_target_version", "unknown"),
                marketing_name=info.get("marketing_name", ""),
            )
        )
    return tuple(gpus)


def detect_environment(rocm_root: Path | None = None) -> EnvironmentReport:
    """One-shot capability probe used by ``pyrocprof doctor``.

    Never raises for a missing ROCm: the report simply marks components as
    not found.
    """
    root = rocm_root or _default_rocm_root()
    version = get_rocm_version(root)
    rocprofv3 = find_rocprofv3(root)
    sdk_lib = find_librocprofiler_sdk(root)
    kfd = KFD_DEVICE.exists()
    gpus = list_gpus()
    return EnvironmentReport(
        rocm_root=root,
        rocm_version=version,
        rocprofv3_path=rocprofv3,
        sdk_library_path=sdk_lib,
        kfd_available=kfd,
        gpus=gpus,
    )


def require_rocprofv3(rocm_root: Path | None = None) -> str:
    """Like :func:`find_rocprofv3` but raises a helpful error when missing."""
    found = find_rocprofv3(rocm_root)
    if found is None:
        raise Rocprofv3NotFoundError(
            "rocprofv3 was not found. Install ROCm (https://rocm.docs.amd.com) or set "
            "the ROCPROFV3 environment variable to the full path of the rocprofv3 binary."
        )
    return found


def _default_rocm_root() -> Path | None:
    env_root = os.environ.get("ROCM_PATH") or os.environ.get("ROCm_ROOT")
    if env_root:
        return Path(env_root)
    if DEFAULT_ROCM_ROOT.is_dir():
        return DEFAULT_ROCM_ROOT
    return None


def _node_sort_key(name: str) -> tuple[int, str]:
    try:
        return (0, f"{int(name):010d}")
    except ValueError:
        return (1, name)


def _parse_topology_properties(text: str) -> dict[str, str]:
    """Parse a KFD topology ``properties`` file into a dict.

    Format is ``key: value`` per line; unknown lines are skipped.
    """
    result: dict[str, str] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        result[key.strip()] = value.strip()
    return result
