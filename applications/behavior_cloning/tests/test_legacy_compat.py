"""Compatibility patch tests with synthetic source text, not a simulator."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from nidar_bc import legacy_compat as compat


class CompatibilityTests(unittest.TestCase):
    def test_known_source_and_idempotence(self):
        before = b"def discover():\n    docker_path = '/usr/local/nvidia/lib64'\n"
        after = before.replace(b"    docker_path", b"    if exists('/usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0'):\n        return '/usr/lib/x86_64-linux-gnu'\n    docker_path")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"mujoco_py/builder.py"
            path.parent.mkdir()
            path.write_bytes(before)
            with patch.object(compat, "ORIGINAL_SHA", hashlib.sha256(before).hexdigest()), \
                 patch.object(compat, "PATCHED_SHA", hashlib.sha256(after).hexdigest()):
                compat.patch_builder(d)
                self.assertEqual(path.read_bytes(), after)
                self.assertEqual(compat.patch_builder(d), "Already patched")

    def test_unknown_source_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"mujoco_py/builder.py"
            path.parent.mkdir()
            path.write_bytes(b"unrecognized source")
            with self.assertRaises(ValueError):
                compat.patch_builder(d)
            self.assertEqual(path.read_bytes(), b"unrecognized source")

    def test_robosuite_python_310_import_fix(self):
        before = b"from collections import Iterable\n"
        after = b"from collections.abc import Iterable\n"
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"robosuite/models/arenas/multi_table_arena.py"
            path.parent.mkdir(parents=True)
            path.write_bytes(before)
            with patch.object(compat, "ROBOSUITE_ORIGINAL_SHA", hashlib.sha256(before).hexdigest()), \
                 patch.object(compat, "ROBOSUITE_PATCHED_SHA", hashlib.sha256(after).hexdigest()):
                compat.patch_robosuite(d)
                self.assertEqual(path.read_bytes(), after)
                self.assertEqual(compat.patch_robosuite(d), "Already patched")
