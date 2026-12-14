"""Tests for profile_command / profile_script with a fake runner (no ROCm)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from pyrocprof.errors import ProfileRunError, ProfileTimeoutError, Rocprofv3NotFoundError
from pyrocprof.profiler import profile_command, profile_script

from .conftest import FAKE_JSON_TEXT, FakeRunner


@pytest.fixture
def runner_with_output(tmp_path: Path) -> FakeRunner:
    return FakeRunner(write_files={"pyrocprof-abcd1234.json": FAKE_JSON_TEXT})


class TestProfileCommand:
    def test_happy_path_parses_json(
        self, fake_rocprofv3: Path, runner_with_output: FakeRunner
    ) -> None:
        result = profile_command(
            ["python3", "app.py"], runner=runner_with_output, output_dir=None, keep=True
        )
        assert result.returncode == 0
        assert result.parse is not None
        assert result.kernel_count == 3
        assert "3" in result.summary()

    def test_argv_construction(self, fake_rocprofv3: Path, runner_with_output: FakeRunner) -> None:
        profile_command(["python3", "app.py"], runner=runner_with_output, keep=True)
        argv = runner_with_output.calls[0]
        assert argv[0] == str(fake_rocprofv3)
        assert "--kernel-trace" in argv
        assert "on" in argv
        assert "--output-format" in argv
        assert "json" in argv
        assert "--" in argv
        assert argv[-2:] == ["python3", "app.py"]
        # unique output file to avoid collisions
        out_file_idx = argv.index("--output-file")
        assert argv[out_file_idx + 1].startswith("pyrocprof-")

    def test_trace_flags_toggle(self, fake_rocprofv3: Path) -> None:
        runner = FakeRunner()
        profile_command(
            ["true"],
            kernel_trace=False,
            hip_trace=True,
            memory_copy_trace=True,
            marker_trace=True,
            stats=False,
            runner=runner,
        )
        argv = runner.calls[0]
        assert "--kernel-trace" not in argv
        assert "--hip-trace" in argv
        assert "--memory-copy-trace" in argv
        assert "--marker-trace" in argv
        assert "--stats" not in argv

    def test_extra_args_appended(self, fake_rocprofv3: Path) -> None:
        runner = FakeRunner()
        profile_command(["true"], extra_args=["--log-level", "error"], runner=runner)
        argv = runner.calls[0]
        assert "--log-level" in argv
        # extra args come before the "--" separator
        assert argv.index("--log-level") < argv.index("--")

    def test_timeout_raises(self, fake_rocprofv3: Path) -> None:
        runner = FakeRunner(raises=subprocess.TimeoutExpired(cmd="rocprofv3", timeout=5))
        with pytest.raises(ProfileTimeoutError, match="timed out after 5s"):
            profile_command(["sleep", "100"], timeout=5.0, runner=runner)

    def test_launch_os_error_wrapped(self, fake_rocprofv3: Path) -> None:
        runner = FakeRunner(raises=OSError("no exec"))
        with pytest.raises(ProfileRunError, match="failed to launch"):
            profile_command(["true"], runner=runner)

    def test_empty_command_rejected(self, fake_rocprofv3: Path) -> None:
        with pytest.raises(ProfileRunError, match="non-empty"):
            profile_command([], runner=FakeRunner())

    def test_missing_rocprofv3_raises(self, no_rocprofv3: None) -> None:
        with pytest.raises(Rocprofv3NotFoundError):
            profile_command(["true"], runner=FakeRunner())

    def test_nonzero_returncode_recorded_with_warning(self, fake_rocprofv3: Path) -> None:
        runner = FakeRunner(
            returncode=3, stderr="app crashed", write_files={"r.json": FAKE_JSON_TEXT}
        )
        result = profile_command(["false"], runner=runner, keep=True)
        assert result.returncode == 3
        assert any("exited with code 3" in w for w in result.warnings)
        assert result.stderr == "app crashed"

    def test_no_output_files_warns(self, fake_rocprofv3: Path) -> None:
        runner = FakeRunner(write_files={})
        result = profile_command(["true"], runner=runner, keep=True)
        assert result.parse is None
        assert any("no parsable output" in w for w in result.warnings)
        assert "no parsable output" in result.summary()

    def test_config_files_excluded_from_parsing(self, fake_rocprofv3: Path) -> None:
        # FakeRunner always writes a *_config.json echo next to the data file;
        # the parser must pick the data file, not the config.
        runner = FakeRunner(write_files={"pyrocprof-deadbeef.json": FAKE_JSON_TEXT})
        result = profile_command(["true"], runner=runner, keep=True)
        assert result.parse is not None
        assert result.kernel_count == 3

    def test_csv_fallback_when_no_json(self, fake_rocprofv3: Path) -> None:
        from .conftest import FAKE_CSV_TEXT

        runner = FakeRunner(write_files={"kernel_trace.csv": FAKE_CSV_TEXT})
        result = profile_command(["true"], runner=runner, keep=True)
        assert result.parse is not None
        assert result.parse.format == "csv"
        assert result.kernel_count == 2

    def test_temp_dir_cleaned_when_not_keep(self, fake_rocprofv3: Path) -> None:
        import tempfile

        runner = FakeRunner(write_files={"r.json": FAKE_JSON_TEXT})
        with tempfile.TemporaryDirectory(prefix="pyrocprof-") as tmpdir:
            result = profile_command(["true"], runner=runner, output_dir=tmpdir, keep=False)
        assert result.output_dir == Path()
        assert result.parse is not None
        # The explicit output dir was removed after the run.
        assert not Path(tmpdir).exists()

    def test_output_dir_created(self, fake_rocprofv3: Path, tmp_path: Path) -> None:
        out = tmp_path / "nested" / "out"
        runner = FakeRunner(write_files={"r.json": FAKE_JSON_TEXT})
        result = profile_command(["true"], runner=runner, output_dir=out, keep=True)
        assert out.is_dir()
        assert result.output_dir == out


class TestProfileScript:
    def test_profiles_script_with_current_python(
        self, fake_rocprofv3: Path, tmp_path: Path
    ) -> None:
        script = tmp_path / "app.py"
        script.write_text("print('hi')\n", encoding="utf-8")
        runner = FakeRunner(write_files={"r.json": FAKE_JSON_TEXT})
        result = profile_script(script, runner=runner, keep=True)
        argv = runner.calls[0]
        assert str(script) in argv
        assert result.parse is not None

    def test_custom_interpreter(self, fake_rocprofv3: Path, tmp_path: Path) -> None:
        script = tmp_path / "app.sh"
        script.write_text("#!/bin/sh\n", encoding="utf-8")
        runner = FakeRunner()
        profile_script(script, python="/bin/sh", runner=runner)
        assert runner.calls[0][-2:] == ["/bin/sh", str(script)]

    def test_missing_script_raises(self, fake_rocprofv3: Path, tmp_path: Path) -> None:
        with pytest.raises(ProfileRunError, match="script not found"):
            profile_script(tmp_path / "absent.py", runner=FakeRunner())

    def test_extra_args_forwarded(self, fake_rocprofv3: Path, tmp_path: Path) -> None:
        script = tmp_path / "app.py"
        script.write_text("", encoding="utf-8")
        runner = FakeRunner()
        profile_script(script, extra_args=["-X", "dev"], runner=runner)
        argv = runner.calls[0]
        assert argv[-3:] == ["-X", "dev", str(script)]
