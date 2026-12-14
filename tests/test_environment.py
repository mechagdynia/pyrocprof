"""Tests for environment detection (fully mocked — no real ROCm required)."""

from __future__ import annotations

from pathlib import Path

import pytest

from pyrocprof.environment import (
    GpuInfo,
    _parse_topology_properties,
    detect_environment,
    find_librocprofiler_sdk,
    find_rocprofv3,
    get_rocm_version,
    list_gpus,
    require_rocprofv3,
)
from pyrocprof.errors import Rocprofv3NotFoundError

# ---------------------------------------------------------------------------
# find_rocprofv3
# ---------------------------------------------------------------------------


class TestFindRocprofv3:
    def test_found_via_env_var(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        script = tmp_path / "rocprofv3"
        script.write_text("#!/bin/sh\n", encoding="utf-8")
        script.chmod(0o755)
        monkeypatch.setenv("ROCPROFV3", str(script))
        assert find_rocprofv3() == str(script)

    def test_env_var_pointing_at_missing_file_falls_through(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ROCPROFV3", str(tmp_path / "nope"))
        monkeypatch.setattr("pyrocprof.environment.DEFAULT_ROCM_ROOT", tmp_path / "absent")
        result = find_rocprofv3(which=lambda name: None)
        assert result is None

    def test_found_under_rocm_root_bin(self, fake_rocm_root: Path) -> None:
        found = find_rocprofv3(fake_rocm_root, which=lambda name: None)
        assert found == str(fake_rocm_root / "bin" / "rocprofv3")

    def test_found_via_which(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("ROCPROFV3", raising=False)
        monkeypatch.setattr("pyrocprof.environment.DEFAULT_ROCM_ROOT", tmp_path / "absent")
        fake = tmp_path / "usr" / "bin" / "rocprofv3"
        fake.parent.mkdir(parents=True)
        fake.write_text("#!/bin/sh\n", encoding="utf-8")

        def fake_which(name: str, **_: object) -> Path:
            assert name == "rocprofv3"
            return fake

        assert find_rocprofv3(which=fake_which) == str(fake)

    def test_not_found_anywhere(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("ROCPROFV3", raising=False)
        monkeypatch.setattr("pyrocprof.environment.DEFAULT_ROCM_ROOT", tmp_path / "absent")
        assert find_rocprofv3(which=lambda name: None) is None

    def test_rocm_path_env_override(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("ROCPROFV3", raising=False)
        monkeypatch.setenv("ROCM_PATH", str(tmp_path / "custom-rocm"))
        script = tmp_path / "custom-rocm" / "bin" / "rocprofv3"
        script.parent.mkdir(parents=True)
        script.write_text("#!/bin/sh\n", encoding="utf-8")
        script.chmod(0o755)
        assert find_rocprofv3(which=lambda name: None) == str(script)


class TestRequireRocprofv3:
    def test_raises_helpful_error_when_missing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("ROCPROFV3", raising=False)
        monkeypatch.setattr("pyrocprof.environment.DEFAULT_ROCM_ROOT", tmp_path / "absent")
        # Patch shutil.which usage inside the module by passing through env.
        monkeypatch.setenv("PATH", "")
        with pytest.raises(Rocprofv3NotFoundError, match="ROCPROFV3"):
            require_rocprofv3()

    def test_returns_path_when_present(self, fake_rocprofv3: Path) -> None:
        assert require_rocprofv3() == str(fake_rocprofv3)


# ---------------------------------------------------------------------------
# get_rocm_version
# ---------------------------------------------------------------------------


class TestGetRocmVersion:
    def test_reads_version_file(self, tmp_path: Path) -> None:
        vf = tmp_path / "version"
        vf.write_text("7.1.1\n", encoding="utf-8")
        assert get_rocm_version(version_file=vf) == "7.1.1"

    def test_missing_file_returns_none(self, tmp_path: Path) -> None:
        assert get_rocm_version(version_file=tmp_path / "absent") is None

    def test_empty_file_returns_none(self, tmp_path: Path) -> None:
        vf = tmp_path / "version"
        vf.write_text("  \n", encoding="utf-8")
        assert get_rocm_version(version_file=vf) is None

    def test_rocm_root_derives_version_file(self, fake_rocm_root: Path) -> None:
        assert get_rocm_version(fake_rocm_root) == "7.1.1"


# ---------------------------------------------------------------------------
# find_librocprofiler_sdk
# ---------------------------------------------------------------------------


class TestFindLibrocprofilerSdk:
    def test_found_in_rocm_root_lib(self, fake_rocm_root: Path) -> None:
        found = find_librocprofiler_sdk(fake_rocm_root)
        assert found is not None
        assert found.endswith("librocprofiler-sdk.so.1")

    def test_not_found(self, tmp_path: Path) -> None:
        found = find_librocprofiler_sdk(tmp_path / "absent", search_dirs=())
        # ctypes.util may find a system library; on test machines without ROCm
        # the result must at least not point inside the fake root.
        assert found is None or "absent" not in found

    def test_versioned_variant_discovered(self, tmp_path: Path) -> None:
        root = tmp_path / "rocm"
        (root / "lib").mkdir(parents=True)
        (root / "lib" / "librocprofiler-sdk.so.1.2.3").write_bytes(b"\x00")
        found = find_librocprofiler_sdk(root)
        assert found is not None
        assert "librocprofiler-sdk.so.1.2.3" in found


# ---------------------------------------------------------------------------
# list_gpus / topology parsing
# ---------------------------------------------------------------------------


def _make_topology(tmp_path: Path, nodes: dict[str, str]) -> Path:
    topo = tmp_path / "topology" / "nodes"
    for node_id, props in nodes.items():
        node_dir = topo / node_id
        node_dir.mkdir(parents=True)
        (node_dir / "properties").write_text(props, encoding="utf-8")
    return topo


class TestListGpus:
    def test_lists_gpu_agents(self, tmp_path: Path) -> None:
        topo = _make_topology(
            tmp_path,
            {
                "0": "gfx_target_version: 110000\nmarket_name: cpu\n",
                "1": "gfx_target_version: 110000\n"
                "marketing_name: AMD Radeon RX 7900 XTX\nmax_engine_clock: 2500\n",
                "2": "",  # offline / masked node
            },
        )
        gpus = list_gpus(topology_dir=topo)
        assert len(gpus) == 2
        assert gpus[0].node_id == 0
        assert gpus[1].node_id == 1
        assert "7900" in gpus[1].name

    def test_empty_topology(self, tmp_path: Path) -> None:
        assert list_gpus(topology_dir=tmp_path / "absent") == ()

    def test_all_nodes_empty(self, tmp_path: Path) -> None:
        topo = _make_topology(tmp_path, {"0": "", "1": "  \n"})
        assert list_gpus(topology_dir=topo) == ()

    def test_node_without_gfx_target(self, tmp_path: Path) -> None:
        topo = _make_topology(tmp_path, {"5": "some_other_prop: 1\n"})
        gpus = list_gpus(topology_dir=topo)
        assert len(gpus) == 1
        assert gpus[0].name == "unknown"


class TestParseTopologyProperties:
    def test_parses_key_value_lines(self) -> None:
        result = _parse_topology_properties("gfx_target_version: 110000\nname: gpu\n")
        assert result == {"gfx_target_version": "110000", "name": "gpu"}

    def test_skips_lines_without_colon(self) -> None:
        assert _parse_topology_properties("garbage\nkey: value\n") == {"key": "value"}

    def test_empty_input(self) -> None:
        assert _parse_topology_properties("") == {}


# ---------------------------------------------------------------------------
# detect_environment / EnvironmentReport
# ---------------------------------------------------------------------------


class TestDetectEnvironment:
    def test_full_report_with_fake_root(self, fake_rocm_root: Path, tmp_path: Path) -> None:
        topo = _make_topology(tmp_path, {"1": "marketing_name: AMD Radeon RX 7900 XTX\n"})
        import pyrocprof.environment as env_mod

        original = env_mod.KFD_TOPOLOGY
        env_mod.KFD_TOPOLOGY = topo
        try:
            report = detect_environment(fake_rocm_root)
        finally:
            env_mod.KFD_TOPOLOGY = original
        assert report.rocm_version == "7.1.1"
        assert report.rocprofv3_path is not None
        assert report.sdk_library_path is not None
        assert report.gpu_count == 1
        assert report.rocm_present
        assert report.rocprofv3_present
        text = report.render()
        assert "7.1.1" in text
        assert "pyrocprof environment report" in text

    def test_report_renders_missing_components(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("ROCPROFV3", raising=False)
        monkeypatch.delenv("ROCM_PATH", raising=False)
        monkeypatch.setenv("PATH", "")
        monkeypatch.setattr("pyrocprof.environment.DEFAULT_ROCM_ROOT", tmp_path / "absent")
        monkeypatch.setattr("pyrocprof.environment.KFD_TOPOLOGY", tmp_path / "absent-topo")
        report = detect_environment()
        assert not report.rocm_present
        assert not report.rocprofv3_present
        assert report.sdk_library_path is None or isinstance(report.sdk_library_path, str)
        text = report.render()
        assert "NOT FOUND" in text

    def test_gpu_info_str_variants(self) -> None:
        a = GpuInfo(node_id=1, name="gfx1100", marketing_name="RX 7900 XTX")
        b = GpuInfo(node_id=0, name="gfx1100")
        assert "RX 7900 XTX" in str(a)
        assert str(b) == "Agent-0: gfx1100"
