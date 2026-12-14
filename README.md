# pyrocprof

[![PyPI version](https://img.shields.io/pypi/v/pyrocprof.svg)](https://pypi.org/project/pyrocprof/)
[![Python versions](https://img.shields.io/pypi/pyversions/pyrocprof.svg)](https://pypi.org/project/pyrocprof/)
[![CI](https://github.com/mechagdynia/pyrocprof/actions/workflows/ci.yml/badge.svg)](https://github.com/mechagdynia/pyrocprof/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Zero dependencies](https://img.shields.io/badge/dependencies-0-brightgreen.svg)](pyproject.toml)
[![ROCm](https://img.shields.io/badge/ROCm-6.0%2B-ED1C24.svg)](https://rocm.docs.amd.com/)
[![Docker](https://img.shields.io/badge/Docker-GHCR-2496ED?logo=docker&logoColor=white)](https://github.com/mechagdynia/pyrocprof/pkgs/container/pyrocprof)
[![Docker Build](https://github.com/mechagdynia/pyrocprof/actions/workflows/docker.yml/badge.svg)](https://github.com/mechagdynia/pyrocprof/actions/workflows/docker.yml)

**Lightweight, zero-dependency Python wrapper around the `rocprofv3` CLI (ROCm rocprofiler-sdk)**

Running `rocprofv3` from Python or CI is painful: its raw JSON/CSV traces are verbose and full of mangled kernel IDs, `roctx` markers need `PYTHONPATH` hacks on Python 3.10–3.14, and there's no clean way to check whether `rocprofv3` and `/dev/kfd` actually work. `pyrocprof` solves all three — it profiles commands cleanly from Python/CLI, parses real traces into demangled kernel names and millisecond durations, and exposes `roctx` mark/range context managers with zero runtime dependencies.

## Why pyrocprof? (vs. raw rocprofv3 CLI)

| Capability | Raw `rocprofv3` CLI | `pyrocprof` |
|---|---|---|
| Kernel symbol resolution | raw `kernel_id` numbers | demangled names resolved from `kernel_symbols` |
| Structured Python output | manual JSON/CSV parsing | typed `ParseResult` / `KernelRecord` dataclasses |
| `roctx` markers | C API only | zero-dep `mark()` / `range_()` context managers |
| CI-ready summaries | hand-rolled post-processing | `pyrocprof run --json` structured payload |
| Runtime dependencies | — | none (stdlib only) |
| Python versions | — | 3.10–3.14, fully typed (`py.typed`) |

## Features

- **Zero dependencies** — stdlib-only runtime, no C++ compilation required
- **Full type annotations** — `py.typed` marker, mypy-strict compatible
- **Environment detection** — `pyrocprof doctor` diagnoses your ROCm installation
- **Flexible profiling** — profile commands or scripts with trace-type toggles
- **Robust parsers** — handle real rocprofv3 JSON/CSV output with error tolerance
- **CLI tool** — `pyrocprof run`, `pyrocprof summary`, `pyrocprof doctor`
- **Optional roctx markers** — lightweight ctypes wrapper for `librocprofiler-sdk-roctx.so`

## Installation

```bash
pip install pyrocprof
```

Requires Python 3.10–3.14. ROCm 6.0+ with `rocprofv3` is needed for profiling; the parsers and environment detection work without ROCm installed.

### Docker

A prebuilt image is published to GitHub Container Registry on every push to `main` and on version tags:

```bash
# Pull the latest image
docker pull ghcr.io/mechagdynia/pyrocprof:latest

# Check your ROCm environment inside a ROCm-enabled container
docker run --rm \
  --device=/dev/kfd --device=/dev/dri \
  -v /opt/rocm:/opt/rocm:ro \
  ghcr.io/mechagdynia/pyrocprof:latest doctor

# Profile a command (mount your code into the container)
docker run --rm \
  --device=/dev/kfd --device=/dev/dri \
  -v /opt/rocm:/opt/rocm:ro \
  -v "$PWD:/work" -w /work \
  ghcr.io/mechagdynia/pyrocprof:latest run -- python3 my_app.py
```

The image entrypoint is `pyrocprof`, so any subcommand works directly: `docker run --rm ghcr.io/mechagdynia/pyrocprof:latest doctor`.

## Quick Start

### Command Line

```bash
# Check your ROCm environment
pyrocprof doctor

# Profile a command
pyrocprof run -- python3 my_app.py

# Summarize an existing trace
pyrocprof summary trace.json
```

### Python API

```python
from pyrocprof import detect_environment, profile_command, parse_json

# Detect ROCm installation
report = detect_environment()
print(report.render())

# Profile a command
result = profile_command(["python3", "app.py"], kernel_trace=True)
print(f"Kernels: {result.parse.kernel_count}, Time: {result.parse.total_kernel_ns / 1e6:.2f} ms")

# Parse an existing trace
parsed = parse_json("trace.json")
for kernel in parsed.kernels[:5]:
    print(f"{kernel.kernel_name}: {kernel.duration_ms:.3f} ms")
```

### Optional roctx Markers

```python
from pyrocprof import mark, range_

# Mark a point in time
mark("checkpoint")

# Time a region
with range_("computation"):
    do_work()
```

The roctx wrapper gracefully degrades to no-op if the ROCm library is unavailable.

## CLI Reference

### `pyrocprof doctor`

Diagnose your ROCm installation:

```bash
pyrocprof doctor [--rocm-root /opt/rocm]
```

Reports Python version, platform, ROCm version, `rocprofv3` location, SDK library, `/dev/kfd` status, and visible GPU agents.

### `pyrocprof run`

Profile a command with kernel/HIP/memory tracing:

```bash
pyrocprof run [OPTIONS] -- COMMAND [ARGS...]
```

**Options:**
- `--no-kernel-trace` — disable kernel dispatch tracing (enabled by default)
- `--hip-trace` — enable HIP API call tracing
- `--memory-copy-trace` — enable memory copy tracing
- `--marker-trace` — enable rocTX marker tracing
- `--no-stats` — skip aggregated statistics
- `--json` — output machine-readable JSON summary
- `--output-dir PATH` — write trace files to a specific directory
- `--timeout SECONDS` — profiling timeout (default: 600)
- `--top N` — show top N kernels in summary (default: 10)
- `--keep` — preserve temporary trace files

### `pyrocprof summary`

Summarize an existing trace file:

```bash
pyrocprof summary [--json] TRACE_FILE
```

Accepts `.json` and `.csv` rocprofv3 outputs. The `--json` flag emits structured data for scripting.

## Python API Reference

### Environment Detection

```python
from pyrocprof import detect_environment, list_gpus

report = detect_environment(rocm_root=Path("/opt/rocm"))
print(report.rocprofv3_path)  # "/opt/rocm/bin/rocprofv3"
print(report.rocm_version)    # "7.1.1"
print(report.gpus)            # (GpuInfo(...), GpuInfo(...))

gpus = list_gpus()  # Enumerate KFD agents from sysfs
```

### Profiling

```python
from pyrocprof import profile_command, profile_script

# Profile an arbitrary command
result = profile_command(
    ["python3", "app.py"],
    kernel_trace=True,
    hip_trace=False,
    output_dir=Path("/tmp/traces"),
    timeout=300.0,
)
print(result.parse.summary())  # Formatted summary table

# Profile a Python script
result = profile_script("app.py", python="/usr/bin/python3")
```

**Returns:** `ProfileResult` with `command`, `returncode`, `duration_s`, `parse` (ParseResult), `warnings`.

### Parsing Traces

```python
from pyrocprof import parse_json, parse_csv

parsed = parse_json("trace.json")  # or parse_csv("trace.csv")
print(parsed.kernel_count)         # 42
print(parsed.total_kernel_ns)      # 123456789
print(parsed.summary())            # Multi-line summary table

for kernel in parsed.kernels:
    print(kernel.kernel_name, kernel.duration_ms)
```

**Returns:** `ParseResult` with `source`, `format`, `kernels` (tuple of `KernelRecord`), `summary_domains` (tuple of `DomainStats`), `metadata`, `warnings`.

### Error Handling

```python
from pyrocprof import (
    Rocprofv3NotFoundError,
    ProfileTimeoutError,
    ProfileRunError,
    ParseError,
)

try:
    result = profile_command(["false"], timeout=5.0)
except Rocprofv3NotFoundError:
    print("rocprofv3 not installed")
except ProfileTimeoutError:
    print("Profiling timed out")
except ProfileRunError as e:
    print(f"Command failed: {e}")
```

## Common Problems Solved (FAQ)

### How do I profile PyTorch GPU kernels on AMD ROCm?

Install `pyrocprof` and wrap your Python command — kernel dispatches are captured with real demangled names and durations:

```bash
pip install pyrocprof
pyrocprof run -- python3 train.py
```

### How do I parse rocprofv3 JSON or CSV output in Python?

Use the built-in parsers — no manual JSON wrangling, malformed rows are tolerated with warnings:

```python
from pyrocprof import parse_json

result = parse_json("kernel_dispatch.json")
for kernel in result.kernels:
    print(kernel.kernel_name, kernel.duration_ms)
```

### How do I use roctx markers in Python 3.10–3.14 without setting PYTHONPATH?

`pyrocprof` loads `librocprofiler-sdk-roctx.so` via ctypes and degrades to no-op if unavailable — no `LD_LIBRARY_PATH` or `PYTHONPATH` hacks:

```python
from pyrocprof import mark, range_

mark("checkpoint")
with range_("my_region"):
    ...
```

### How do I check if rocprofv3 and /dev/kfd are working in Docker or Linux?

Run `pyrocprof doctor` — it reports the ROCm version, `rocprofv3` location, SDK library, `/dev/kfd` presence, and visible GPU agents:

```bash
pyrocprof doctor
```

## Development

```bash
# Clone and install in development mode
git clone https://github.com/mechagdynia/pyrocprof
cd pyrocprof
python -m venv .venv
.venv/bin/pip install -e .[dev]

# Run tests
.venv/bin/pytest tests/ --cov=pyrocprof --cov-report=term-missing

# Lint and format
.venv/bin/ruff check src tests
.venv/bin/ruff format src tests
.venv/bin/mypy
```

## Why pyrocprof?

- **rocprofv3 is the future** — replaces the deprecated `rocprofv2`; this wrapper targets the modern CLI
- **Pure Python** — no compilation, no complex dependencies, easy to vendor or audit
- **Real-world tested** — parsers verified against actual rocprofv3 output from ROCm 7.1.1
- **Production-ready** — high test coverage, strict type checking, comprehensive error handling

## Example Output

### `pyrocprof doctor`

```
pyrocprof environment report
================================
python:          3.12.16
platform:        Linux x86_64
rocm root:       /opt/rocm
rocm version:    7.1.1
rocprofv3:       /opt/rocm/bin/rocprofv3
sdk library:     /opt/rocm/lib/librocprofiler-sdk.so
/dev/kfd:        present
gpu agents:      2
  - Agent-0: AMD Radeon RX 7900 XTX (gfx1100)
  - Agent-1: AMD Ryzen Threadripper PRO 5995WX
```

### `pyrocprof run` kernel table

Real GPU kernel profiling output from PyTorch 256x256 matmul:

```
 DURATION (ms)  KERNEL
----------------------------------------------------------------------------
         0.032  __amd_rocclr_fillBufferUnAligned
         0.021  void at::native::(anonymous namespace)::distribution_elem...
         0.018  Cijk_Ailk_Bljk_S_B_Bias_HA_S_SAV_UserArgs_MT64x32x32_SN_L...
         0.005  __amd_rocclr_fillBufferUnAligned

pyrocprof summary (json: pyrocprof-d2873ef1_results.json)
----------------------------------------
kernel dispatches: 4
total kernel time: 0.076 ms
  KERNEL_DISPATCH    count=4        total=0.076 ms
top kernels:
      0.032 ms  __amd_rocclr_fillBufferUnAligned
      0.021 ms  void at::native::(anonymous namespace)::distribution_elementwise_grid_stride_kernel...
      0.018 ms  Cijk_Ailk_Bljk_S_B_Bias_HA_S_SAV_UserArgs_MT64x32x32_SN_LDSB0_AFC1_AG0_AGGSUA0...
      0.005 ms  __amd_rocclr_fillBufferUnAligned
```

## License

MIT License — see [LICENSE](LICENSE) file for details.

## Acknowledgments

- **ROCm/rocprofiler-sdk** — the underlying profiling infrastructure (now archived; maintained in ROCm/rocm-systems)
- **rocprofv3** — the command-line profiling tool this wrapper orchestrates
- **AMD ROCm team** — for the comprehensive profiling SDK# coderabbit probe
