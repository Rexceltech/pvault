# SPDX-License-Identifier: AGPL-3.0-or-later
"""Gate 6: Clean-room purity, zero-`torch` boundary, zero aux-head leakage, and LOC ceiling invariants."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import unittest
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_ROOT = _PKG_ROOT.parent

_ZERO_TORCH_MODULES: tuple[str, ...] = (
    "vep_train_v8.constants",
    "vep_train_v8.math_utils",
    "vep_train_v8.data.shards",
    "vep_train_v8.data.gemme34_sidecar",
    "vep_train_v8.data.fold_override",
    "vep_train_v8.data.graph",
    "vep_train_v8.data.evo_graph",
    "vep_train_v8.data.struct3d_features",
    "vep_train_v8.data.evo_features",
    "vep_train_v8.calibration",
    "vep_train_v8.calibration.evo_skip_fold",
    "vep_train_v8.calibration.option_a_bins",
    "vep_train_v8.physics",
    "vep_train_v8.physics.fusion",
    "vep_train_v8.physics.indel_3d",
    "vep_train_v8.physics.indel_hmm",
    "vep_train_v8.wire",
    "vep_train_v8.wire.layout",
    "vep_train_v8.wire.format",
    "vep_train_v8.wire.numpy_infer",
)

_FORBIDDEN_AUX_TOKENS: tuple[str, ...] = (
    "aux_interface",
    "aux_func_sites",
    "aux_dynamics",
    "aux_ddg",
    "disable_all_aux",
    "disable-all-aux",
)


def _iter_non_test_py_files() -> list[Path]:
    return sorted(p for p in _PKG_ROOT.rglob("*.py") if "tests" not in p.relative_to(_PKG_ROOT).parts)


def _iter_imported_roots(tree: ast.AST) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".", 1)[0])
    return roots


class TestPurityAndInvariants(unittest.TestCase):
    def test_zero_legacy_vep_train_imports(self) -> None:
        for py_file in sorted(_PKG_ROOT.rglob("*.py")):
            if py_file.name == "test_shadow_oracle_parity.py":
                continue
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            roots = _iter_imported_roots(tree)
            self.assertNotIn("vep_train", roots, f"Forbidden legacy vep_train import in {py_file}")

    def test_zero_torch_ast_on_boundary_modules(self) -> None:
        for mod_name in _ZERO_TORCH_MODULES:
            rel = Path(*mod_name.split(".")[1:])
            p_file = _PKG_ROOT / f"{rel}.py"
            if not p_file.is_file():
                p_file = _PKG_ROOT / rel / "__init__.py"
            self.assertTrue(p_file.is_file(), f"Missing module file for {mod_name}")
            tree = ast.parse(p_file.read_text(encoding="utf-8"), filename=str(p_file))
            roots = _iter_imported_roots(tree)
            self.assertNotIn("torch", roots, f"Forbidden torch import in zero-torch boundary {p_file}")

    def test_zero_torch_runtime_subprocess(self) -> None:
        code = (
            "import importlib, sys\n"
            f"mods = {_ZERO_TORCH_MODULES!r}\n"
            "for m in mods:\n"
            "    importlib.import_module(m)\n"
            "assert 'torch' not in sys.modules, f'torch leaked into sys.modules!'\n"
            "print('ZERO_TORCH_OK', len(mods))\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(_SCRIPTS_ROOT)
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")
        self.assertIn("ZERO_TORCH_OK", proc.stdout)

    def test_zero_supervised_aux_identifiers(self) -> None:
        for py_file in _iter_non_test_py_files():
            text = py_file.read_text(encoding="utf-8")
            for tok in _FORBIDDEN_AUX_TOKENS:
                self.assertNotIn(tok, text, f"Forbidden aux identifier {tok!r} found in {py_file}")

    def test_file_and_total_loc_ceilings(self) -> None:
        total_loc = 0
        oversized: list[tuple[str, int]] = []
        for py_file in _iter_non_test_py_files():
            n_lines = len(py_file.read_text(encoding="utf-8").splitlines())
            total_loc += n_lines
            if n_lines > 600:
                oversized.append((str(py_file.relative_to(_PKG_ROOT)), n_lines))
        self.assertEqual(oversized, [], f"Non-test files exceed 600 LOC hard ceiling: {oversized}")
        # Clean-slate PVVEP08-only package (~14.6k LOC incl. PVG34S01 sidecar + Stage A hygiene + RM-191 v8.0-fp post-MJ pre/post-temp, e34_only & C2 wire; >68% reduction vs 47k LOC legacy).
        self.assertLessEqual(total_loc, 14750, f"Total non-test LOC {total_loc} exceeds 14750 LOC ceiling")


if __name__ == "__main__":
    unittest.main()
