"""No-network tests for checksum-bound dataset acquisition."""
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from nidar_bc import download_data as data


class DownloadDataTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.path = self.root/"lift.hdf5"
        self.payload = b"synthetic HDF5 fixture, not robot data"
        for name, value in (("SIZE", len(self.payload)), ("SHA256", hashlib.sha256(self.payload).hexdigest())):
            guard = patch.object(data, name, value)
            guard.start()
            self.addCleanup(guard.stop)

    def test_download_and_cached_check(self):
        with patch.object(data, "urlopen", return_value=io.BytesIO(self.payload)) as request:
            receipt = data.download(self.path)
            self.assertEqual(receipt["sha256"], hashlib.sha256(self.payload).hexdigest())
            self.assertEqual(self.path.read_bytes(), self.payload)
            data.download(self.path, check_only=True)
            request.assert_called_once()
        self.assertEqual(list(self.root.glob("*.part")), [])

    def test_reject_changed_source_without_partial_output(self):
        for wrong in (self.payload+b"extra", b"short", b"x"*len(self.payload)):
            with patch.object(data, "urlopen", return_value=io.BytesIO(wrong)):
                with self.assertRaises(ValueError):
                    data.download(self.path)
            self.assertFalse(self.path.exists())
            self.assertEqual(list(self.root.glob("*.part")), [])

    def test_existing_mismatch_is_not_overwritten(self):
        self.path.write_bytes(b"keep")
        with self.assertRaises(ValueError):
            data.download(self.path)
        self.assertEqual(self.path.read_bytes(), b"keep")

    def test_check_only_does_not_download(self):
        with patch.object(data, "urlopen") as request:
            with self.assertRaises(FileNotFoundError):
                data.download(self.path, check_only=True)
            request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
