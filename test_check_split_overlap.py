"""Regression tests for the dataset split checker's command-line contract."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class SplitOverlapTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        for split in ("train", "val", "test"):
            (self.root / split).mkdir()
        (self.root / "train/frame.jpg").write_bytes(b"frame A")

    def check_splits(self, *splits):
        script = Path(__file__).resolve().with_name("check_split_overlap.py")
        return subprocess.run(
            [sys.executable, str(script), *splits],
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=10,
        )

    def test_same_name_and_within_split_copies_are_clean(self):
        (self.root / "train/copy.jpg").write_bytes(b"frame A")
        (self.root / "val/frame.jpg").write_bytes(b"frame B")
        (self.root / "val/labels.txt").write_bytes(b"frame A")
        result = self.check_splits("train", "val")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Shared image", result.stdout)

    def test_counts_shared_content_once_across_three_splits(self):
        nested = Path("val/route 1/renamed.JPG")
        (self.root / nested).parent.mkdir()
        (self.root / nested).write_bytes(b"frame A")
        (self.root / "test/another.jpeg").write_bytes(b"frame A")
        result = self.check_splits("train", "val", "test")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(result.stdout.splitlines()[-1].split()[0], "1")
        for path in (Path("train/frame.jpg"), nested, Path("test/another.jpeg")):
            self.assertIn(str(path), result.stdout)

    def test_matching_first_megabyte_is_insufficient(self):
        prefix = b"x" * (1024 * 1024)
        (self.root / "train/frame.jpg").write_bytes(prefix + b"A")
        (self.root / "val/frame.jpg").write_bytes(prefix + b"B")
        result = self.check_splits("train", "val")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_invalid_inputs_are_distinct_from_overlap(self):
        for splits in (("train",), ("train", "missing"), ("train", "val")):
            with self.subTest(splits=splits):
                result = self.check_splits(*splits)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("error:", result.stderr)
                self.assertEqual(result.stdout, "")
