"""Shared fixtures: fake rocprofv3 outputs and a fake subprocess runner.

Per the rocm-mock-testing skill: every test is deterministic and offline —
no real GPU, no real ROCm, no live processes.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

# ---------------------------------------------------------------------------
# Canned rocprofv3 JSON output matching the real schema produced by
# rocprofiler-sdk-tool (generateJSON.cpp): root key "rocprofiler-sdk-tool",
# buffer_records.kernel_dispatch[], summary[] with cereal statistics blocks.
# ---------------------------------------------------------------------------

FAKE_JSON_DOC: dict[str, Any] = {
    "rocprofiler-sdk-tool": [
        {
            "metadata": {
                "pid": 4242,
                "init_time": 1000,
                "fini_time": 9000,
                "command": "python3 app.py",
                "config": {"kernel_trace": True},
            },
            "agents": [{"name": "gfx1100"}],
            "counters": [],
            "strings": {"callback_records": [], "buffer_records": []},
            "code_objects": [],
            "kernel_symbols": [
                {"id": 7, "mangled_name": "_Z6vectorv", "demangled_name": "void vector()"}
            ],
            "host_functions": [],
            "summary": [
                {
                    "domain": "KERNEL_DISPATCH",
                    "stats": {
                        "count": 3,
                        "sum": 3_000_000,
                        "sqr": 0,
                        "min": 500_000,
                        "max": 1_500_000,
                        "mean": 1_000_000.0,
                        "stddev": 0.0,
                        "variance": 0.0,
                        "percent": 100.0,
                    },
                },
                {
                    "domain": "HIP_API",
                    "stats": {
                        "count": 10,
                        "sum": 50_000,
                        "sqr": 0,
                        "min": 1_000,
                        "max": 9_000,
                        "mean": 5_000.0,
                        "stddev": 0.0,
                        "variance": 0.0,
                        "percent": 0.0,
                    },
                },
            ],
            "callback_records": {"counter_collection": [], "spm_counter_collection": []},
            "buffer_records": {
                "kernel_dispatch": [
                    {
                        "kind": 0,
                        "start_timestamp": 100_000,
                        "end_timestamp": 1_600_000,
                        "dispatch_info": {
                            "kernel_id": 7,
                            "queue_id": {"handle": 1},
                            "workgroup_size": [64, 1, 1],
                            "grid_size": [1024, 1, 1],
                        },
                        "stream_id": {"handle": 2},
                        "thread_id": 4242,
                        "correlation_id": {"id": 11},
                        "kernel_name": "void vector()",
                    },
                    {
                        "start_timestamp": 2_000_000,
                        "end_timestamp": 2_500_000,
                        "dispatch_info": {
                            "kernel_id": 8,
                            "queue_id": {"handle": 1},
                        },
                        "stream_id": {"handle": 2},
                        "thread_id": 4242,
                    },
                    {
                        "start_timestamp": 3_000_000,
                        "end_timestamp": 3_500_000,
                        "dispatch_info": {
                            "kernel_id": 9,
                            "queue_id": {"handle": 3},
                            "start_timestamp": 500_000,
                            "end_timestamp": 1_000_000,
                        },
                    },
                ],
                "hip_api": [{"name": "hipLaunchKernel", "start_timestamp": 1, "end_timestamp": 2}],
                "memory_copy": [],
            },
        }
    ]
}

FAKE_JSON_TEXT = json.dumps(FAKE_JSON_DOC)

# Canned kernel_trace CSV with the exact 22-column header from generateCSV.cpp.
FAKE_CSV_TEXT = """\
Kind,Agent_Id,Queue_Id,Stream_Id,Thread_Id,Dispatch_Id,Kernel_Id,Kernel_Name,Correlation_Id,Start_Timestamp,End_Timestamp,LDS_Block_Size,Scratch_Size,VGPR_Count,Accum_VGPR_Count,SGPR_Count,Workgroup_Size_X,Workgroup_Size_Y,Workgroup_Size_Z,Grid_Size_X,Grid_Size_Y,Grid_Size_Z
Dispatch,Agent-1,1,2,4242,0,7,"void vector()",11,100000,1600000,0,0,32,0,48,64,1,1,1024,1,1
Dispatch,Agent-1,1,2,4242,1,8,"void scalar()",12,2000000,2500000,0,0,16,0,24,64,1,1,512,1,1
"""


@pytest.fixture
def fake_json_file(tmp_path: Path) -> Path:
    p = tmp_path / "results.json"
    p.write_text(FAKE_JSON_TEXT, encoding="utf-8")
    return p


@pytest.fixture
def fake_csv_file(tmp_path: Path) -> Path:
    p = tmp_path / "kernel_trace.csv"
    p.write_text(FAKE_CSV_TEXT, encoding="utf-8")
    return p


class FakeCompleted:
    """Mimics subprocess.CompletedProcess."""

    def __init__(
        self,
        returncode: int = 0,
        stdout: str = "",
        stderr: str = "",
        elapsed_s: float = 0.5,
    ) -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.elapsed_s = elapsed_s


class FakeRunner:
    """Injectable stand-in for subprocess.run.

    Records the argv it was called with and optionally materializes output
    files into the output directory parsed from argv, simulating rocprofv3.
    """

    def __init__(
        self,
        returncode: int = 0,
        stderr: str = "",
        write_files: dict[str, str] | None = None,
        raises: BaseException | None = None,
    ) -> None:
        self.returncode = returncode
        self.stderr = stderr
        self.write_files = write_files or {}
        self.raises = raises
        self.calls: list[list[str]] = []

    def __call__(
        self,
        argv: list[str],
        *,
        capture_output: bool = False,
        text: bool = False,
        timeout: float | None = None,
    ) -> FakeCompleted:
        self.calls.append(argv)
        if self.raises is not None:
            raise self.raises
        # Materialize fake outputs where rocprofv3 would have written them.
        out_dir = _extract_option(argv, "--output-directory")
        out_file = _extract_option(argv, "--output-file")
        if out_dir is not None:
            target = Path(out_dir)
            target.mkdir(parents=True, exist_ok=True)
            for name, content in self.write_files.items():
                (target / name).write_text(content, encoding="utf-8")
            # rocprofv3 always echoes a config file; include it to exercise
            # the exclusion logic.
            if out_file:
                (target / f"{out_file}_config.json").write_text(
                    json.dumps({"echo": True}), encoding="utf-8"
                )
        return FakeCompleted(returncode=self.returncode, stderr=self.stderr)


def _extract_option(argv: list[str], option: str) -> str | None:
    for idx, item in enumerate(argv):
        if item == option and idx + 1 < len(argv):
            return argv[idx + 1]
    return None


@pytest.fixture
def fake_rocprofv3(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create an executable fake rocprofv3 and point the env var at it."""
    script = tmp_path / "bin" / "rocprofv3"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    script.chmod(0o755)
    monkeypatch.setenv("ROCPROFV3", str(script))
    return script


@pytest.fixture
def no_rocprofv3(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure rocprofv3 cannot be found (empty PATH, no env overrides)."""
    monkeypatch.delenv("ROCPROFV3", raising=False)
    monkeypatch.delenv("ROCM_PATH", raising=False)
    monkeypatch.delenv("ROCm_ROOT", raising=False)
    monkeypatch.setenv("PATH", "")
    # Also make /opt/rocm look absent by hiding the default root.
    monkeypatch.setattr("pyrocprof.environment.DEFAULT_ROCM_ROOT", Path("/nonexistent-rocm"))


@pytest.fixture
def fake_rocm_root(tmp_path: Path) -> Path:
    """A fake ROCm installation tree under tmp_path."""
    root = tmp_path / "rocm"
    (root / "bin").mkdir(parents=True)
    (root / "lib").mkdir(parents=True)
    (root / ".info").mkdir()
    (root / ".info" / "version").write_text("7.1.1\n", encoding="utf-8")
    script = root / "bin" / "rocprofv3"
    script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    script.chmod(0o755)
    (root / "lib" / "librocprofiler-sdk.so.1").write_bytes(b"\x00fake")
    return root


def make_timeout_exc() -> subprocess.TimeoutExpired:
    return subprocess.TimeoutExpired(cmd="rocprofv3", timeout=1.0)
