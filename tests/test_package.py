"""Smoke tests for package surface: imports, exports, version, py.typed."""

from __future__ import annotations

from pathlib import Path

import pyrocprof


class TestPackageSurface:
    def test_version(self) -> None:
        assert pyrocprof.__version__ == "0.1.0"

    def test_all_exports_importable(self) -> None:
        for name in pyrocprof.__all__:
            assert hasattr(pyrocprof, name), f"missing export: {name}"

    def test_no_third_party_runtime_imports(self) -> None:
        """Runtime modules must only import stdlib + each other (AST-based)."""
        import ast
        import sys

        stdlib = set(sys.stdlib_module_names)
        src = Path(pyrocprof.__file__).parent
        offenders: list[str] = []
        for module_file in sorted(src.glob("*.py")):
            tree = ast.parse(module_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    roots = [alias.name.split(".")[0] for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    if node.level:  # relative import within the package
                        continue
                    roots = [node.module.split(".")[0]] if node.module else []
                else:
                    continue
                for root in roots:
                    if root not in stdlib and root != "pyrocprof":
                        offenders.append(f"{module_file.name}: {root}")
        assert not offenders, f"non-stdlib runtime imports: {offenders}"

    def test_py_typed_marker_shipped(self) -> None:
        marker = Path(pyrocprof.__file__).parent / "py.typed"
        assert marker.is_file()
