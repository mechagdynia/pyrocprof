"""Tests for the optional roctx ctypes wrapper (fake library, no ROCm)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from pyrocprof import roctx


@pytest.fixture
def reset_backend() -> Iterator[None]:
    yield
    roctx.configure(None)
    roctx._backend._load_attempted = True  # avoid auto-detect on host
    roctx._backend._lib = None


class FakeRoctxC:
    """ctypes-compatible stand-in recording calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []
        self.roctxMarkA = _Recorder(self.calls, "mark")
        self.roctxRangePushA = _Recorder(self.calls, "push")
        self.roctxRangePop = _Recorder(self.calls, "pop")


class _Recorder:
    def __init__(self, calls: list, kind: str) -> None:
        self._calls = calls
        self._kind = kind
        self.argtypes = None
        self.restype = None

    def __call__(self, *args: object) -> None:
        self._calls.append((self._kind, args))


@pytest.fixture
def fake_lib(monkeypatch: pytest.MonkeyPatch) -> FakeRoctxC:
    fake = FakeRoctxC()
    monkeypatch.setattr(roctx._backend, "_load_attempted", True)
    monkeypatch.setattr(roctx._backend, "_lib", fake)
    return fake


class TestMarkRange:
    def test_mark_calls_roctx(self, fake_lib: FakeRoctxC) -> None:
        with roctx.mark("hello"):
            pass
        # The wrapper encodes to UTF-8 bytes before hitting ctypes.
        assert ("mark", (b"hello",)) in fake_lib.calls

    def test_range_push_pop_balanced(self, fake_lib: FakeRoctxC) -> None:
        with roctx.range_("step"):
            pass
        kinds = [kind for kind, _ in fake_lib.calls]
        assert kinds == ["push", "pop"]
        assert ("push", (b"step",)) in fake_lib.calls

    def test_range_pop_on_exception(self, fake_lib: FakeRoctxC) -> None:
        with pytest.raises(RuntimeError), roctx.range_("boom"):
            raise RuntimeError("x")
        kinds = [kind for kind, _ in fake_lib.calls]
        assert kinds == ["push", "pop"]

    def test_noop_without_library(
        self, reset_backend: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(roctx._backend, "_load_attempted", True)
        monkeypatch.setattr(roctx._backend, "_lib", None)
        # Must not raise even though no library is present.
        with roctx.mark("silent"):
            pass
        with roctx.range_("silent"):
            pass
        assert roctx.is_available() is False


class TestBackendLoading:
    def test_explicit_path_loaded(self, reset_backend: None, tmp_path: Path) -> None:
        # Build a real shared object is overkill; instead verify candidate
        # path construction includes the explicit path and env overrides.
        monkey_env = tmp_path / "roctx.so"
        monkey_env.write_bytes(b"\x00")
        roctx.configure(str(monkey_env))
        candidates = roctx._backend._candidate_paths()
        assert Path(str(monkey_env)) in candidates
        assert any("librocprofiler-sdk-roctx.so" in str(c) for c in candidates)

    def test_env_var_candidate_first(
        self, reset_backend: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_lib = tmp_path / "env-roctx.so"
        env_lib.write_bytes(b"\x00")
        monkeypatch.setenv("ROCCTX_LIBRARY", str(env_lib))
        roctx.configure(None)
        candidates = roctx._backend._candidate_paths()
        assert candidates[0] == env_lib

    def test_load_failure_is_tolerated(
        self, reset_backend: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Point at a file that is not a real ELF; CDLL must fail gracefully.
        bogus = tmp_path / "not-a-lib.so"
        bogus.write_text("garbage", encoding="utf-8")
        monkeypatch.setenv("ROCCTX_LIBRARY", str(bogus))
        monkeypatch.setenv("ROCM_PATH", str(tmp_path / "absent-rocm"))
        roctx.configure(None)
        roctx._backend._load_attempted = False
        roctx._backend._lib = None
        # ensure auto-detect cannot find a host library either
        monkeypatch.setattr(roctx.ctypes.util, "find_library", lambda name: None)
        assert roctx.is_available() is False
