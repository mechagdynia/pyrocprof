"""Tests for the pyrocprof CLI (argparse + subcommands, fully mocked)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from pyrocprof import cli
from pyrocprof.profiler import ProfileResult

from .conftest import FAKE_JSON_TEXT, FakeRunner


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Every CLI test runs without touching the real ROCm installation."""
    monkeypatch.delenv("ROCPROFV3", raising=False)
    monkeypatch.delenv("ROCM_PATH", raising=False)
    monkeypatch.delenv("ROCm_ROOT", raising=False)
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr("pyrocprof.environment.DEFAULT_ROCM_ROOT", tmp_path / "absent")


class TestDoctor:
    def test_doctor_runs_without_rocm(
        self, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ) -> None:
        rc = cli.main(["doctor"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "pyrocprof environment report" in out
        assert "NOT FOUND" in out

    def test_doctor_with_fake_root(
        self, capsys: pytest.CaptureFixture[str], fake_rocm_root: Path
    ) -> None:
        rc = cli.main(["doctor", "--rocm-root", str(fake_rocm_root)])
        assert rc == 0
        out = capsys.readouterr().out
        assert "7.1.1" in out


class TestRun:
    def test_run_requires_command(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = cli.main(["run", "--"])
        assert rc == 2
        assert "no command given" in capsys.readouterr().err

    def test_run_profiles_and_prints(
        self,
        capsys: pytest.CaptureFixture[str],
        fake_rocprofv3: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        runner = FakeRunner(write_files={"r.json": FAKE_JSON_TEXT})
        monkeypatch.setattr(cli, "profile_command", _fixed_runner(runner))
        rc = cli.main(["run", "--", "python3", "app.py"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "DURATION (ms)" in out
        assert "kernel dispatches: 3" in out

    def test_run_json_output(
        self,
        capsys: pytest.CaptureFixture[str],
        fake_rocprofv3: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        runner = FakeRunner(write_files={"r.json": FAKE_JSON_TEXT})
        monkeypatch.setattr(cli, "profile_command", _fixed_runner(runner))
        rc = cli.main(["run", "--json", "--", "true"])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["kernel_count"] == 3
        assert payload["returncode"] == 0

    def test_run_propagates_failure_code(
        self,
        capsys: pytest.CaptureFixture[str],
        fake_rocprofv3: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        runner = FakeRunner(returncode=7, write_files={"r.json": FAKE_JSON_TEXT})
        monkeypatch.setattr(cli, "profile_command", _fixed_runner(runner))
        rc = cli.main(["run", "--", "false"])
        assert rc == 7

    def test_run_missing_rocprofv3_error(self, capsys: pytest.CaptureFixture[str]) -> None:
        # no_rocprofv3 isolation is active via fixture; real profile_command
        # must raise Rocprofv3NotFoundError which main() converts to rc=1.
        rc = cli.main(["run", "--", "true"])
        assert rc == 1
        assert "rocprofv3" in capsys.readouterr().err.lower()


class TestSummary:
    def test_summary_json_file(
        self, capsys: pytest.CaptureFixture[str], fake_json_file: Path
    ) -> None:
        rc = cli.main(["summary", str(fake_json_file)])
        assert rc == 0
        out = capsys.readouterr().out
        assert "kernel dispatches: 3" in out

    def test_summary_csv_file(
        self, capsys: pytest.CaptureFixture[str], fake_csv_file: Path
    ) -> None:
        rc = cli.main(["summary", str(fake_csv_file)])
        assert rc == 0
        assert "kernel dispatches: 2" in capsys.readouterr().out

    def test_summary_json_mode(
        self, capsys: pytest.CaptureFixture[str], fake_json_file: Path
    ) -> None:
        rc = cli.main(["summary", "--json", str(fake_json_file)])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["kernel_count"] == 3
        assert payload["format"] == "json"
        assert len(payload["domains"]) == 2

    def test_summary_missing_file(self, capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
        rc = cli.main(["summary", str(tmp_path / "absent.json")])
        assert rc == 2
        assert "not found" in capsys.readouterr().err

    def test_summary_unsupported_extension(
        self, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ) -> None:
        p = tmp_path / "trace.pftrace"
        p.write_text("x", encoding="utf-8")
        rc = cli.main(["summary", str(p)])
        assert rc == 2
        assert "unsupported file type" in capsys.readouterr().err


class TestVersion:
    def test_version_flag(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as excinfo:
            cli.main(["--version"])
        assert excinfo.value.code == 0
        assert "pyrocprof" in capsys.readouterr().out


class TestRunHelp:
    def test_run_help_flag(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as excinfo:
            cli.main(["run", "--help"])
        assert excinfo.value.code == 0
        out = capsys.readouterr().out
        assert "usage: pyrocprof run" in out
        assert "--no-kernel-trace" in out

    def test_run_short_help_flag(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as excinfo:
            cli.main(["run", "-h"])
        assert excinfo.value.code == 0
        assert "usage: pyrocprof run" in capsys.readouterr().out


class TestRunInvalidFlags:
    def test_invalid_timeout_value(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = cli.main(["run", "--timeout", "not_a_number", "--", "true"])
        assert rc == 2
        assert "--timeout requires a numeric value" in capsys.readouterr().err

    def test_invalid_top_value(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = cli.main(["run", "--top", "xyz", "--", "true"])
        assert rc == 2
        assert "--top requires an integer value" in capsys.readouterr().err


class TestRunFlags:
    """Exercise the manual 'run' subcommand parser (_parse_run_args)."""

    def test_output_dir_timeout_top_parsed(self) -> None:
        ns, cmd = cli._parse_run_args(
            ["--output-dir", "/tmp/out", "--timeout", "30", "--top", "5", "--", "true"]
        )
        assert ns.output_dir == Path("/tmp/out")
        assert ns.timeout == 30.0
        assert ns.top == 5
        assert cmd == ["true"]

    def test_missing_value_for_value_flag_raises(self) -> None:
        with pytest.raises(Exception, match="requires a value"):
            cli._parse_run_args(["--output-dir"])

    def test_command_without_separator(self) -> None:
        ns, cmd = cli._parse_run_args(["--json", "python3", "app.py"])
        assert ns.json is True
        assert cmd == ["python3", "app.py"]

    def test_boolean_flags_set(self) -> None:
        ns, _ = cli._parse_run_args(
            [
                "--no-kernel-trace",
                "--hip-trace",
                "--memory-copy-trace",
                "--marker-trace",
                "--no-stats",
                "--keep",
                "true",
            ]
        )
        assert ns.no_kernel_trace is True
        assert ns.hip_trace is True
        assert ns.memory_copy_trace is True
        assert ns.marker_trace is True
        assert ns.no_stats is True
        assert ns.keep is True


def _fixed_runner(runner: FakeRunner) -> Callable[..., ProfileResult]:
    """Wrap profile_command so it uses the fake runner but real argv building."""
    from collections.abc import Sequence
    from typing import Any

    from pyrocprof import profiler

    def _run(command: Sequence[str], **kwargs: Any) -> ProfileResult:
        kwargs["runner"] = runner
        kwargs.setdefault("keep", True)
        return profiler.profile_command(command, **kwargs)

    return _run
