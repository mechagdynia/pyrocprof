"""``pyrocprof`` command-line interface.

Subcommands:

* ``pyrocprof doctor``            — environment & capability report
* ``pyrocprof run -- <cmd> ...``  — profile a command under rocprofv3
* ``pyrocprof summary <file>``    — summarize an existing rocprofv3 output
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .environment import detect_environment
from .errors import PyrocprofError
from .parser import parse_csv, parse_json, summary_table
from .profiler import profile_command


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pyrocprof",
        description="Lightweight wrapper around the rocprofv3 CLI (ROCm rocprofiler-sdk).",
    )
    parser.add_argument("--version", action="version", version=f"pyrocprof {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor", help="show ROCm environment and capability report")
    doctor.add_argument("--rocm-root", type=Path, default=None, help="ROCm install root")

    # NOTE: the "run" subcommand is parsed manually in main() (argparse
    # subparsers cannot cleanly swallow an arbitrary command line after "--"),
    # but it is still declared here so --help lists it.
    sub.add_parser("run", help="profile a command under rocprofv3")

    summary = sub.add_parser("summary", help="summarize an existing rocprofv3 output file")
    summary.add_argument("file", type=Path, help="rocprofv3 JSON or CSV output file")
    summary.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    summary.add_argument("--top", type=int, default=10, help="rows in the kernel table")

    return parser


#: Flags accepted by ``pyrocprof run`` and whether they consume a value.
_RUN_FLAGS: dict[str, bool] = {
    "--no-kernel-trace": False,
    "--hip-trace": False,
    "--memory-copy-trace": False,
    "--marker-trace": False,
    "--no-stats": False,
    "--keep": False,
    "--json": False,
    "--output-dir": True,
    "--timeout": True,
    "--top": True,
}


def _parse_run_args(tokens: list[str]) -> tuple[argparse.Namespace, list[str]]:
    """Split ``run`` tokens into pyrocprof flags and the profiled command.

    The command boundary is the first ``--`` if present; otherwise the command
    starts at the first token that is not a recognized pyrocprof flag (or the
    value of a preceding flag that takes one).
    """
    namespace = argparse.Namespace(
        no_kernel_trace=False,
        hip_trace=False,
        memory_copy_trace=False,
        marker_trace=False,
        no_stats=False,
        keep=False,
        json=False,
        output_dir=None,
        timeout=600.0,
        top=10,
    )
    command: list[str] = []
    idx = 0
    seen_separator = False
    while idx < len(tokens):
        token = tokens[idx]
        if token == "--":
            seen_separator = True
            idx += 1
            break
        if token in ("-h", "--help"):
            _print_run_help()
            raise SystemExit(0)
        if token in _RUN_FLAGS:
            if _RUN_FLAGS[token]:
                if idx + 1 >= len(tokens):
                    raise PyrocprofError(f"{token} requires a value")
                value = tokens[idx + 1]
                if token == "--output-dir":
                    setattr(namespace, _flag_attr(token), Path(value))
                elif token == "--timeout":
                    try:
                        setattr(namespace, _flag_attr(token), float(value))
                    except ValueError as exc:
                        msg = f"--timeout requires a numeric value, got: {value!r}"
                        raise PyrocprofError(msg) from exc
                elif token == "--top":
                    try:
                        setattr(namespace, _flag_attr(token), int(value))
                    except ValueError as exc:
                        msg = f"--top requires an integer value, got: {value!r}"
                        raise PyrocprofError(msg) from exc
                idx += 2
                continue
            setattr(namespace, _flag_attr(token), True)
            idx += 1
            continue
        # First non-flag token: everything from here on is the command.
        command = tokens[idx:]
        break
    if seen_separator or not command:
        # Collect whatever follows the separator (or nothing).
        command.extend(tokens[idx:])
    if not command:
        raise _NoCommandError()
    return namespace, command


def _print_run_help() -> None:
    """Print usage help for the ``run`` subcommand."""
    print("usage: pyrocprof run [OPTIONS] -- COMMAND [ARGS...]")
    print()
    print("Profile a command under rocprofv3.")
    print()
    print("options:")
    print("  -h, --help              show this help message and exit")
    print("  --no-kernel-trace       disable kernel dispatch tracing (enabled by default)")
    print("  --hip-trace             enable HIP API call tracing")
    print("  --memory-copy-trace     enable memory copy tracing")
    print("  --marker-trace          enable rocTX marker tracing")
    print("  --no-stats              skip aggregated statistics")
    print("  --json                  output machine-readable JSON summary")
    print("  --output-dir PATH       write trace files to a specific directory")
    print("  --timeout SECONDS       profiling timeout (default: 600)")
    print("  --top N                 show top N kernels in summary (default: 10)")
    print("  --keep                  preserve temporary trace files")


def _flag_attr(flag: str) -> str:
    return flag.lstrip("-").replace("-", "_")


class _NoCommandError(PyrocprofError):
    """Internal sentinel: ``run`` was given no command to profile."""


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    raw = list(argv) if argv is not None else list(sys.argv[1:])

    # argparse's subparsers choke on a bare "--" separator followed by an
    # arbitrary command line, so "run" is dispatched manually.
    if raw and raw[0] == "run":
        try:
            namespace, command = _parse_run_args(raw[1:])
        except _NoCommandError:
            print(
                "error: no command given; use: pyrocprof run -- <cmd> [args...]",
                file=sys.stderr,
            )
            return 2
        except PyrocprofError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        try:
            result = profile_command(
                command,
                kernel_trace=not namespace.no_kernel_trace,
                hip_trace=namespace.hip_trace,
                memory_copy_trace=namespace.memory_copy_trace,
                marker_trace=namespace.marker_trace,
                stats=not namespace.no_stats,
                output_dir=namespace.output_dir,
                keep=namespace.keep,
                timeout=namespace.timeout,
            )
        except PyrocprofError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        return _report_run(result, json_mode=namespace.json, top=namespace.top)

    args = parser.parse_args(raw)

    try:
        if args.command == "doctor":
            report = detect_environment(args.rocm_root)
            print(report.render())
            return 0
        if args.command == "summary":
            return _cmd_summary(args)
    except PyrocprofError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    parser.error(f"unknown command: {args.command}")
    return 2  # unreachable


def _report_run(result: object, *, json_mode: bool, top: int) -> int:
    from .profiler import ProfileResult

    assert isinstance(result, ProfileResult)
    parse = result.parse
    if json_mode:
        import json

        payload: dict[str, object] = {
            "returncode": result.returncode,
            "duration_s": result.duration_s,
            "output_dir": str(result.output_dir),
            "warnings": list(result.warnings),
        }
        if parse is not None:
            payload["kernel_count"] = parse.kernel_count
            payload["total_kernel_ns"] = parse.total_kernel_ns
            payload["kernels"] = [
                {
                    "name": k.kernel_name,
                    "duration_ns": k.duration_ns,
                    "start_ns": k.start_ns,
                    "end_ns": k.end_ns,
                }
                for k in parse.kernels
            ]
        print(json.dumps(payload, indent=2))
    else:
        if parse is not None and parse.kernels:
            print(summary_table(parse, top=top))
            print()
        print(result.summary())
        if result.warnings:
            print("\nwarnings:")
            for warning in result.warnings:
                print(f"  - {warning}")
    return 0 if result.returncode == 0 else result.returncode


def _cmd_summary(args: argparse.Namespace) -> int:
    path = Path(args.file)
    if not path.is_file():
        print(f"error: file not found: {path}", file=sys.stderr)
        return 2

    suffix = path.suffix.lower()
    if suffix == ".json":
        result = parse_json(path)
    elif suffix == ".csv":
        result = parse_csv(path)
    else:
        print(f"error: unsupported file type '{suffix}' (expected .json or .csv)", file=sys.stderr)
        return 2

    if args.json:
        import json

        payload: dict[str, object] = {
            "source": str(path),
            "format": result.format,
            "kernel_count": result.kernel_count,
            "total_kernel_ns": result.total_kernel_ns,
            "warnings": list(result.warnings),
            "kernels": [
                {
                    "name": k.kernel_name,
                    "duration_ns": k.duration_ns,
                    "start_ns": k.start_ns,
                    "end_ns": k.end_ns,
                }
                for k in result.kernels
            ],
            "domains": [
                {
                    "domain": d.domain,
                    "count": d.count,
                    "total_ns": d.total_ns,
                }
                for d in result.domains
            ],
        }
        print(json.dumps(payload, indent=2))
    else:
        if result.kernels:
            print(summary_table(result, top=args.top))
            print()
        print(result.summary())
        if result.warnings:
            print("\nwarnings:")
            for warning in result.warnings:
                print(f"  - {warning}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
