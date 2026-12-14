"""pyrocprof: lightweight Python wrapper around the rocprofv3 CLI.

Zero runtime dependencies. Pure Python. Works with ROCm 6.x / 7.x on
Python 3.10 - 3.14.

Quick start::

    from pyrocprof import detect_environment, profile_command, parse_json

    report = detect_environment()
    result = profile_command(["python3", "my_app.py"], kernel_trace=True)
    print(result.summary())

    # Or parse outputs produced earlier by rocprofv3 directly:
    data = parse_json("results.json")
"""

from __future__ import annotations

from .environment import EnvironmentReport, detect_environment, list_gpus
from .errors import (
    EnvironmentError,
    ProfileRunError,
    ProfileTimeoutError,
    PyrocprofError,
    Rocprofv3NotFoundError,
)
from .parser import (
    KernelRecord,
    ParseResult,
    parse_csv,
    parse_json,
    summary_table,
)
from .profiler import ProfileResult, profile_command, profile_script
from .roctx import mark, range_

__version__ = "0.1.0"

__all__ = [
    "EnvironmentError",
    "EnvironmentReport",
    "KernelRecord",
    "ParseResult",
    "ProfileResult",
    "ProfileRunError",
    "ProfileTimeoutError",
    "PyrocprofError",
    "Rocprofv3NotFoundError",
    "__version__",
    "detect_environment",
    "list_gpus",
    "mark",
    "parse_csv",
    "parse_json",
    "profile_command",
    "profile_script",
    "range_",
    "summary_table",
]
