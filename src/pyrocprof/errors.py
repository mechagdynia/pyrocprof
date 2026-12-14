"""Exception hierarchy for pyrocprof."""

from __future__ import annotations


class PyrocprofError(Exception):
    """Base class for all errors raised by pyrocprof."""


class EnvironmentError(PyrocprofError):
    """ROCm environment is missing or incomplete."""


class Rocprofv3NotFoundError(EnvironmentError):
    """The ``rocprofv3`` binary could not be located on this system."""


class ProfileTimeoutError(PyrocprofError):
    """A profiling run exceeded its allotted wall-clock timeout."""

    def __init__(self, timeout: float, command: str) -> None:
        super().__init__(f"profiling run timed out after {timeout:g}s: {command}")
        self.timeout = timeout
        self.command = command


class ProfileRunError(PyrocprofError):
    """The ``rocprofv3`` invocation failed (non-zero exit or unusable output)."""

    def __init__(self, message: str, returncode: int | None = None) -> None:
        super().__init__(message)
        self.returncode = returncode


class ParseError(PyrocprofError):
    """A rocprofv3 output file could not be parsed."""
