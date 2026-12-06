"""No-network checks of the published policy catalog and downloader routing."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from nidar_bc import download_policies as policies


class PolicyDownloadTests(unittest.TestCase):
    def test_selected_policies_and_pinned_urls(self):
        catalog = json.loads((policies.ROOT/"policy_downloads.json").read_text())
        self.assertRegex(catalog["revision"], r"^[a-f0-9]{40}$")
        with patch.object(policies.downloader, "ensure_artifact") as fetch:
            policies.download(Path("weights"), list(policies.METHODS), [0, 1, 2], True)
        self.assertEqual(fetch.call_count, 12)
        for call in fetch.call_args_list:
            artifact = call.args[1]
            self.assertEqual(artifact["revision"], catalog["revision"])
            self.assertIn(catalog["revision"], policies.downloader.artifact_url(artifact))
            self.assertTrue(artifact["filename"].startswith("bc/lift_c4_v1/"))
            self.assertNotIn("..", Path(artifact["target"]).parts)
            self.assertFalse(Path(artifact["target"]).is_absolute())
            self.assertRegex(artifact["sha256"], r"^[a-f0-9]{64}$")
            self.assertTrue(call.kwargs["check_only"])

    def test_invalid_selection_is_rejected(self):
        for methods, seeds in ((["unknown"], [0]), (["film_nir"], [3]), ([], [0])):
            with self.assertRaises(ValueError):
                policies.download(Path("weights"), methods, seeds)
