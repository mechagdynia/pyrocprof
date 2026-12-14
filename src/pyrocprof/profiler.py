"""Run commands under ``rocprofv3`` and collect structured results.

``rocprofv3`` wraps a *launched* process: it cannot attach to an already
running Python interpreter. The API here is therefore built around
subprocess execution, which is the only reliable integration point:

* :func:`profile_command` runs an arbitrary command line under rocprofv3.
* :func:`profile_script` runs a Python (or other) script file under rocprofv3.

Both return a :class:`ProfileResult` with parsed kernel records and domain
statistics.
"""

from __future__ import annotations

import subprocess
import tempfile
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .environment import require_rocprofv3
from .errors import ProfileRunError, ProfileTimeoutError
from .parser import DomainStats, KernelRecord, ParseResult, parse_csv, parse_json


@dataclass(frozen=True)
class ProfileResult:
    """Outcome of one rocprofv3 run."""

    command: list[str]
    returncode: int
    duration_s: float
    output_dir: Path
    parse: ParseResult | None = None
    stderr: str = ""
    warnings: tuple[str, ...] = field(default_factory=tuple)

    @property
    def kernel_count(self) -> int:
        return len(self.kernels)

    @property
    def kernels(self) -> tuple[KernelRecord, ...]:
        return self.parse.kernels if self.parse else ()

    @property
    def domains(self) -> tuple[DomainStats, ...]:
        return self.parse.domains if self.parse else ()

    def summary(self) -> str:
        if self.parse is None:
            return (
                f"rocprofv3 exited with code {self.returncode}; no parsable output "
                f"in {self.output_dir}"
            )
        return self.parse.summary()


def profile_command(
    command: Sequence[str],
    *,
    kernel_trace: bool = True,
    hip_trace: bool = False,
    memory_copy_trace: bool = False,
    marker_trace: bool = False,
    stats: bool = True,
    output_dir: str | Path | None = None,
    keep: bool = False,
    timeout: float | None = 600.0,
    extra_args: Sequence[str] = (),
    rocm_root: Path | None = None,
    runner: object | None = None,
) -> ProfileResult:
    """Profile ``command`` under rocprofv3 and parse the JSON result.

    Args:
        command: the full command line to run (e.g. ``["python3", "app.py"]``).
        kernel_trace: enable GPU kernel dispatch tracing (default on).
        hip_trace: enable HIP runtime API tracing.
        memory_copy_trace: enable memory copy tracing.
        marker_trace: enable ROCTx marker tracing.
        stats: also request rocprofv3 summary statistics.
        output_dir: where rocprofv3 writes its results (temp dir by default).
        keep: keep the raw output directory even on success (temp dirs are
            removed unless ``keep=True``).
        timeout: wall-clock seconds before the run is killed (None = no limit).
        extra_args: additional raw rocprofv3 flags appended verbatim.
        rocm_root: override ROCm installation root for binary lookup.
        runner: injectable subprocess runner for tests (must implement
            ``run(argv, capture_output, text, timeout)`` returning a
            CompletedProcess-like object).

    Raises:
        Rocprofv3NotFoundError: rocprofv3 is not installed / not on PATH.
        ProfileTimeoutError: the run exceeded ``timeout``.
        ProfileRunError: rocprofv3 itself failed to start.
    """
    if not command:
        raise ProfileRunError("command must be a non-empty list")

    rocprofv3 = require_rocprofv3(rocm_root)
    out_dir = Path(output_dir) if output_dir else Path(tempfile.mkdtemp(prefix="pyrocprof-"))
    out_dir.mkdir(parents=True, exist_ok=True)

    argv = _build_argv(
        rocprofv3,
        out_dir,
        kernel_trace=kernel_trace,
        hip_trace=hip_trace,
        memory_copy_trace=memory_copy_trace,
        marker_trace=marker_trace,
        stats=stats,
        extra_args=extra_args,
        command=command,
    )

    run_fn = runner or subprocess.run
    try:
        completed = run_fn(  # type: ignore[operator]
            argv, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired as exc:
        raise ProfileTimeoutError(timeout or 0.0, " ".join(command)) from exc
    except OSError as exc:
        raise ProfileRunError(f"failed to launch rocprofv3: {exc}") from exc

    duration = float(getattr(completed, "elapsed_s", 0.0) or 0.0)
    result = _collect_results(
        argv=list(command),
        out_dir=out_dir,
        returncode=int(getattr(completed, "returncode", -1)),
        stderr=str(getattr(completed, "stderr", "") or ""),
        keep=keep,
        duration_s=duration,
    )
    return result


def profile_script(
    script_path: str | Path,
    *,
    python: str | None = None,
    **kwargs: object,
) -> ProfileResult:
    """Convenience wrapper: profile a script file with the current (or given) Python.

    Equivalent to ``profile_command([python, str(script_path), *extra])`` but
    resolves the interpreter for you.
    """
    import sys

    script = Path(script_path)
    if not script.is_file():
        raise ProfileRunError(f"script not found: {script}")
    interpreter = python or sys.executable
    extra: Sequence[str] = kwargs.pop("extra_args", ())  # type: ignore[assignment]
    extra_list: list[str] = [*extra, str(script)] if extra else [str(script)]
    return profile_command([interpreter, *extra_list], **kwargs)  # type: ignore[arg-type]


def _build_argv(
    rocprofv3: str,
    out_dir: Path,
    *,
    kernel_trace: bool,
    hip_trace: bool,
    memory_copy_trace: bool,
    marker_trace: bool,
    stats: bool,
    extra_args: Sequence[str],
    command: Sequence[str],
) -> list[str]:
    argv = [rocprofv3]
    if kernel_trace:
        argv += ["--kernel-trace", "on"]
    if hip_trace:
        argv += ["--hip-trace", "on"]
    if memory_copy_trace:
        argv += ["--memory-copy-trace", "on"]
    if marker_trace:
        argv += ["--marker-trace", "on"]
    if stats:
        argv += ["--stats", "on"]
    argv += ["--output-format", "json"]
    # Unique output file so repeated runs never collide, even in a shared dir.
    argv += ["--output-file", f"pyrocprof-{uuid.uuid4().hex[:8]}"]
    argv += ["--output-directory", str(out_dir)]
    argv += list(extra_args)
    argv += ["--", *command]
    return argv


def _collect_results(
    argv: list[str],
    out_dir: Path,
    returncode: int,
    stderr: str,
    keep: bool,
    duration_s: float,
) -> ProfileResult:
    warnings: list[str] = []
    parse: ParseResult | None = None

    json_files = sorted(out_dir.rglob("*.json"))
    # Exclude rocprofv3's own *_config.json echo files.
    data_files = [f for f in json_files if not f.name.endswith("_config.json")]
    if data_files:
        parse = parse_json(data_files[-1])
        warnings.extend(parse.warnings)
    else:
        csv_files = sorted(out_dir.rglob("*.csv"))
        if csv_files:
            parse = parse_csv(csv_files[-1])
            warnings.extend(parse.warnings)
        else:
            warnings.append(f"no parsable output files found in {out_dir}")

    if returncode != 0:
        warnings.append(f"target command exited with code {returncode}")

    if not keep:
        _cleanup_dir(out_dir)

    return ProfileResult(
        command=argv,
        returncode=returncode,
        duration_s=duration_s,
        output_dir=out_dir if keep else Path(),
        parse=parse,
        stderr=stderr,
        warnings=tuple(warnings),
    )


def _cleanup_dir(path: Path) -> None:
    try:
        for child in sorted(path.rglob("*"), reverse=True):
            if child.is_dir():
                child.rmdir()
        path.rmdir()
    except OSError:
        pass  # best effort; never fail a profiling run over cleanup
