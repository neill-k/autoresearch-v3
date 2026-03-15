from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from golden_stream_test import prepare_stream_dump_data_path


class GoldenStreamTestHelpers(unittest.TestCase):
    def test_prepare_stream_dump_data_path_duplicates_single_train_shard(self) -> None:
        tempdir = tempfile.TemporaryDirectory(prefix="golden-stream-test-")
        try:
            worktree = Path(tempdir.name)
            data_root = worktree / "speedrun" / "data" / "fineweb10B"
            data_root.mkdir(parents=True)
            shard = data_root / "fineweb_train_000001.bin"
            shard.write_bytes(b"fixture")
            (data_root / "fineweb_val_000000.bin").write_bytes(b"val")
            data_path = prepare_stream_dump_data_path(worktree)
            duplicate = data_root / "fineweb_train_999999.bin"
            self.assertEqual(data_path, worktree / "speedrun")
            self.assertTrue(duplicate.exists())
            self.assertEqual(duplicate.read_bytes(), b"fixture")
        finally:
            tempdir.cleanup()


if __name__ == "__main__":
    unittest.main()
