"""Modern checkpoint and one-epoch synthetic smoke; no simulator is needed."""
import argparse
from pathlib import Path
import tempfile
import unittest
import torch
from packaging.version import Version

from nidar_bc.common import policy_checkpoint
from nidar_bc.train import train
import test_core


@unittest.skipUnless(Version(torch.__version__) >= Version("2.6.0") and hasattr(torch.serialization, "safe_globals"), "PyTorch >= 2.6 required")
class ModernTests(unittest.TestCase):
    def test_synthetic_training_and_reload(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path, _ = test_core.CoreTests().fixture(root)
            args = argparse.Namespace(data=path, method="film_nir", seed=0, epochs=1,
                batch_size=2, lr=None, baseline=None, device="cpu", threads=1, output=root/"nir")
            train(args)
            parent, p = policy_checkpoint(root/"nir/best.pt")
            self.assertEqual(p["epoch"], 1)
            args.method, args.epochs, args.output, args.baseline = "film_r_residual", 1, root/"r", root/"nir/best.pt"
            train(args)
            child, _ = policy_checkpoint(root/"r/best.pt")
            for k, value in parent.state_dict().items():
                self.assertTrue(torch.equal(value, child.policy.state_dict()[k]))


if __name__ == "__main__":
    unittest.main()
