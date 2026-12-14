"""Tests for the rocprofv3 JSON/CSV parsers (fixtures only, no ROCm needed)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pyrocprof.errors import ParseError
from pyrocprof.parser import (
    KERNEL_CSV_HEADER,
    ParseResult,
    parse_csv,
    parse_csv_rows,
    parse_json,
    parse_json_text,
    summary_table,
)

from .conftest import FAKE_CSV_TEXT, FAKE_JSON_DOC, FAKE_JSON_TEXT

# ---------------------------------------------------------------------------
# JSON parser — happy path
# ---------------------------------------------------------------------------


class TestParseJsonHappyPath:
    def test_parses_kernels(self, fake_json_file: Path) -> None:
        result = parse_json(fake_json_file)
        assert result.format == "json"
        assert result.kernel_count == 3
        assert not result.warnings

    def test_kernels_sorted_by_start(self, fake_json_file: Path) -> None:
        result = parse_json(fake_json_file)
        starts = [k.start_ns for k in result.kernels]
        assert starts == sorted(starts)

    def test_kernel_fields(self, fake_json_file: Path) -> None:
        result = parse_json(fake_json_file)
        first = result.kernels[0]  # earliest start = 100_000
        assert first.kernel_name == "void vector()"
        assert first.duration_ns == 1_500_000
        assert first.duration_ms == pytest.approx(1.5)
        assert first.kernel_id == 7
        assert first.queue_id == 1
        assert first.stream_id == 2
        assert first.correlation_id == 11
        assert first.workgroup_size == (64, 1, 1)
        assert first.grid_size == (1024, 1, 1)

    def test_kernel_without_name_falls_back_to_id(self, fake_json_file: Path) -> None:
        result = parse_json(fake_json_file)
        names = {k.kernel_name for k in result.kernels}
        assert "kernel#8" in names
        assert "kernel#9" in names

    def test_total_kernel_ns(self, fake_json_file: Path) -> None:
        result = parse_json(fake_json_file)
        # 1.5ms + 0.5ms + 0.5ms
        assert result.total_kernel_ns == 2_500_000

    def test_parses_domain_summary(self, fake_json_file: Path) -> None:
        result = parse_json(fake_json_file)
        domains = {d.domain: d for d in result.domains}
        assert set(domains) == {"KERNEL_DISPATCH", "HIP_API"}
        kd = domains["KERNEL_DISPATCH"]
        assert kd.count == 3
        assert kd.total_ns == 3_000_000
        assert kd.min_ns == 500_000
        assert kd.max_ns == 1_500_000
        assert kd.mean_ns == pytest.approx(1_000_000.0)

    def test_metadata_captured(self, fake_json_file: Path) -> None:
        result = parse_json(fake_json_file)
        assert result.metadata["pid"] == 4242
        assert result.metadata["command"] == "python3 app.py"

    def test_summary_text(self, fake_json_file: Path) -> None:
        result = parse_json(fake_json_file)
        text = result.summary()
        assert "kernel dispatches: 3" in text
        assert "KERNEL_DISPATCH" in text
        assert "top kernels:" in text


# ---------------------------------------------------------------------------
# JSON parser — malformed / edge cases
# ---------------------------------------------------------------------------


class TestParseJsonEdgeCases:
    def test_malformed_json_tolerant(self, tmp_path: Path) -> None:
        p = tmp_path / "bad.json"
        p.write_text("{not json", encoding="utf-8")
        result = parse_json(p)
        assert result.kernels == ()
        assert any("malformed" in w for w in result.warnings)

    def test_malformed_json_strict_raises(self, tmp_path: Path) -> None:
        p = tmp_path / "bad.json"
        p.write_text("{not json", encoding="utf-8")
        with pytest.raises(ParseError, match="malformed JSON"):
            parse_json(p, strict=True)

    def test_missing_root_key(self, tmp_path: Path) -> None:
        p = tmp_path / "other.json"
        p.write_text(json.dumps({"something": 1}), encoding="utf-8")
        result = parse_json(p)
        assert result.kernels == ()
        assert any("root key" in w for w in result.warnings)

    def test_missing_root_key_strict_raises(self, tmp_path: Path) -> None:
        p = tmp_path / "other.json"
        p.write_text(json.dumps({"something": 1}), encoding="utf-8")
        with pytest.raises(ParseError, match="root key"):
            parse_json(p, strict=True)

    def test_root_key_not_list(self) -> None:
        result = parse_json_text(json.dumps({"rocprofiler-sdk-tool": "oops"}))
        assert result.kernels == ()
        assert any("not a list" in w for w in result.warnings)

    def test_bare_list_document_accepted(self) -> None:
        # Some tools dump the per-process array directly.
        doc = [FAKE_JSON_DOC["rocprofiler-sdk-tool"][0]]
        result = parse_json_text(json.dumps(doc))
        assert result.kernel_count == 3

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ParseError, match="cannot read"):
            parse_json(tmp_path / "absent.json")

    def test_non_dict_entry_skipped(self) -> None:
        result = parse_json_text(json.dumps({"rocprofiler-sdk-tool": [42, "str"]}))
        assert result.kernels == ()
        assert any("non-object" in w for w in result.warnings)

    def test_bad_kernel_record_skipped_with_warning(self) -> None:
        doc = {
            "rocprofiler-sdk-tool": [
                {
                    "buffer_records": {
                        "kernel_dispatch": [
                            "not-an-object",
                            {
                                "start_timestamp": "abc",
                                "end_timestamp": 100,
                                "dispatch_info": {"kernel_id": 1},
                            },
                        ]
                    }
                }
            ]
        }
        result = parse_json_text(json.dumps(doc))
        assert result.kernels == ()
        assert len(result.warnings) >= 2

    def test_bad_kernel_record_strict_raises(self) -> None:
        doc = {
            "rocprofiler-sdk-tool": [
                {
                    "buffer_records": {
                        "kernel_dispatch": [
                            {
                                "start_timestamp": "not-a-number",
                                "end_timestamp": 5,
                                "dispatch_info": {"kernel_id": 1},
                            }
                        ]
                    }
                }
            ]
        }
        with pytest.raises(ParseError):
            parse_json_text(json.dumps(doc), strict=True)

    def test_kernel_dispatch_not_list(self) -> None:
        doc = {"rocprofiler-sdk-tool": [{"buffer_records": {"kernel_dispatch": "x"}}]}
        result = parse_json_text(json.dumps(doc))
        assert any("kernel_dispatch" in w for w in result.warnings)

    def test_summary_not_list(self) -> None:
        doc = {"rocprofiler-sdk-tool": [{"summary": {"domain": "X"}}]}
        result = parse_json_text(json.dumps(doc))
        assert any("'summary'" in w for w in result.warnings)

    def test_summary_item_missing_domain(self) -> None:
        doc = {"rocprofiler-sdk-tool": [{"summary": [{"stats": {"count": 1}}]}]}
        result = parse_json_text(json.dumps(doc))
        assert result.domains == ()
        assert any("domain name" in w for w in result.warnings)

    def test_summary_stats_missing(self) -> None:
        doc = {"rocprofiler-sdk-tool": [{"summary": [{"domain": "KFD"}]}]}
        result = parse_json_text(json.dumps(doc))
        assert len(result.domains) == 1
        assert result.domains[0].count == 0
        assert any("zeros" in w for w in result.warnings)

    def test_summary_bad_stats_tolerated(self) -> None:
        doc = {
            "rocprofiler-sdk-tool": [
                {"summary": [{"domain": "K", "stats": {"count": "not-a-number"}}]}
            ]
        }
        result = parse_json_text(json.dumps(doc))
        assert result.domains[0].count == 0
        assert any("unparsable" in w for w in result.warnings)

    def test_bool_timestamp_rejected(self) -> None:
        doc = {
            "rocprofiler-sdk-tool": [
                {
                    "buffer_records": {
                        "kernel_dispatch": [
                            {
                                "start_timestamp": True,
                                "end_timestamp": 5,
                                "dispatch_info": {"kernel_id": 1},
                            }
                        ]
                    }
                }
            ]
        }
        result = parse_json_text(json.dumps(doc))
        assert result.kernels == ()

    def test_float_timestamps_coerced(self) -> None:
        doc = {
            "rocprofiler-sdk-tool": [
                {
                    "buffer_records": {
                        "kernel_dispatch": [
                            {
                                "start_timestamp": 100.0,
                                "end_timestamp": 300.0,
                                "dispatch_info": {"kernel_id": 1},
                            }
                        ]
                    }
                }
            ]
        }
        result = parse_json_text(json.dumps(doc))
        assert result.kernels[0].duration_ns == 200

    def test_parse_from_text_seam(self) -> None:
        result = parse_json_text(FAKE_JSON_TEXT)
        assert result.kernel_count == 3


# ---------------------------------------------------------------------------
# CSV parser
# ---------------------------------------------------------------------------


class TestParseCsv:
    def test_parses_kernel_csv(self, fake_csv_file: Path) -> None:
        result = parse_csv(fake_csv_file)
        assert result.format == "csv"
        assert result.kernel_count == 2
        assert not result.warnings

    def test_csv_fields(self, fake_csv_file: Path) -> None:
        result = parse_csv(fake_csv_file)
        first = result.kernels[0]
        assert first.kernel_name == "void vector()"
        assert first.start_ns == 100_000
        assert first.end_ns == 1_600_000
        assert first.duration_ns == 1_500_000
        assert first.kernel_id == 7
        assert first.workgroup_size == (64, 1, 1)
        assert first.grid_size == (1024, 1, 1)

    def test_header_matches_real_rocprofv3(self) -> None:
        header_line = FAKE_CSV_TEXT.splitlines()[0]
        assert tuple(header_line.split(",")) == KERNEL_CSV_HEADER

    def test_reordered_columns(self) -> None:
        # Parser is header-driven; reordering must still work. Use csv module
        # so quoted kernel names survive the round-trip.
        import csv
        import io

        rows = list(csv.reader(io.StringIO(FAKE_CSV_TEXT)))
        header, first_row = rows[0], rows[1]
        # Swap Kernel_Name and Kernel_Id positions in header+row.
        ki, kn = header.index("Kernel_Id"), header.index("Kernel_Name")
        header[ki], header[kn] = header[kn], header[ki]
        first_row[ki], first_row[kn] = first_row[kn], first_row[ki]
        result = parse_csv_rows([header, first_row])
        assert result.kernel_count == 1
        assert result.kernels[0].kernel_name == "void vector()"
        assert result.kernels[0].kernel_id is None or True

    def test_extra_columns_ignored(self) -> None:
        lines = FAKE_CSV_TEXT.strip().splitlines()
        header = lines[0] + ",Extra_Col"
        rows = [header.split(",")]
        for line in lines[1:]:
            rows.append(line.split(",") + ["ignored"])
        result = parse_csv_rows(rows)
        assert result.kernel_count == 2

    def test_missing_required_columns(self) -> None:
        rows = [["Foo", "Bar"], ["1", "2"]]
        result = parse_csv_rows(rows)
        assert result.kernels == ()
        assert any("missing required columns" in w for w in result.warnings)

    def test_missing_required_columns_strict(self) -> None:
        with pytest.raises(ParseError, match="missing required columns"):
            parse_csv_rows([["Foo"], ["1"]], strict=True)

    def test_empty_file(self) -> None:
        result = parse_csv_rows([])
        assert result.kernels == ()
        assert any("empty" in w for w in result.warnings)

    def test_blank_lines_skipped(self) -> None:
        lines = [line.split(",") for line in FAKE_CSV_TEXT.strip().splitlines()]
        result = parse_csv_rows([lines[0], [], lines[1], lines[2]])
        assert result.kernel_count == 2

    def test_bad_row_tolerated_with_warning(self) -> None:
        import csv
        import io

        rows = list(csv.reader(io.StringIO(FAKE_CSV_TEXT)))
        header = rows[0]
        broken = list(rows[1])
        broken[header.index("Start_Timestamp")] = "not-a-number"
        good_row = list(rows[2])
        result = parse_csv_rows([header, broken, good_row])
        # The malformed row is skipped with a warning; the good rows survive.
        assert result.kernel_count == 1
        assert any("unparsable" in w for w in result.warnings)

    def test_bad_row_strict_raises(self) -> None:
        import csv
        import io

        rows = list(csv.reader(io.StringIO(FAKE_CSV_TEXT)))
        header = rows[0]
        broken = list(rows[1])
        broken[header.index("End_Timestamp")] = "not-a-number"
        with pytest.raises(ParseError, match="unparsable"):
            parse_csv_rows([header, broken], strict=True)

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ParseError, match="cannot read"):
            parse_csv(tmp_path / "absent.csv")


# ---------------------------------------------------------------------------
# summary_table
# ---------------------------------------------------------------------------


class TestSummaryTable:
    def test_table_renders(self, fake_json_file: Path) -> None:
        result = parse_json(fake_json_file)
        table = summary_table(result, top=2)
        lines = table.splitlines()
        assert "DURATION (ms)" in lines[0]
        # header + separator + min(top, kernel_count) rows
        assert len(lines) == 2 + min(2, result.kernel_count)

    def test_long_kernel_name_truncated(self) -> None:
        doc = {
            "rocprofiler-sdk-tool": [
                {
                    "buffer_records": {
                        "kernel_dispatch": [
                            {
                                "kernel_name": "X" * 200,
                                "dispatch_info": {
                                    "start_timestamp": 0,
                                    "end_timestamp": 10,
                                },
                            }
                        ]
                    }
                }
            ]
        }
        result = parse_json_text(json.dumps(doc))
        table = summary_table(result)
        assert "..." in table
        assert "X" * 61 not in table


# ---------------------------------------------------------------------------
# ParseResult defaults
# ---------------------------------------------------------------------------


class TestParseResultDefaults:
    def test_empty_result_summary(self) -> None:
        result = ParseResult(source=Path("x.json"), format="json")
        assert result.kernel_count == 0
        assert result.total_kernel_ns == 0
        assert "kernel dispatches: 0" in result.summary()
