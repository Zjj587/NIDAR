"""Two-frame synthetic API fixture; not evidence of robot task success."""
import argparse
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import h5py
import numpy as np
import torch
from nidar_bc import rollout, scene
from nidar_bc.common import sha
from nidar_bc.frontend import metadata


class RolloutContractTests(unittest.TestCase):
    def test_success_stop_labels_hashes_and_legacy_cleanup(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root/"source.h5"
            with h5py.File(source, "w") as f:
                f.create_dataset("data/demo_0/actions", data=np.zeros((1, 7), np.float32))
            checkpoint = root/"fixture.pt"
            checkpoint.write_bytes(b"synthetic placeholder; checkpoint loader mocked")
            payload = dict(method="film_rgbd", preprocessing=metadata(220.), seed=0,
                           action_mean=torch.zeros(7), action_std=torch.ones(7))
            env = SimpleNamespace(env=SimpleNamespace(control_freq=20., close=Mock()),
                                  step=Mock(return_value=({}, 0., False, {})))
            frame = (np.full((256, 256, 3), 100, np.uint8), np.ones((256, 256), np.float32), {})
            states = [dict(state=np.zeros(2), qpos=np.zeros(2), target=np.array([0.,0.,z]),
                           table_z=.8, success=success) for z, success in ((.82, False), (.85, True))]
            args = argparse.Namespace(source=source, checkpoint=checkpoint, demos="demo_0", device="cpu",
                output=root/"result", nidar_root=None, weights_root=None, full_horizon=False, allow_development=True)
            with patch.object(rollout, "policy_checkpoint", return_value=(lambda x: torch.zeros((1,7)), payload)), \
                 patch.object(scene, "create_env", return_value=env), patch.object(scene, "reset_scene"), \
                 patch.object(scene, "frame", return_value=frame), patch.object(rollout, "state_record", side_effect=states):
                rollout.run(args)
            result = json.loads((args.output/"summary.json").read_text())["results"][0]
            self.assertTrue(result["development_replay"])
            self.assertEqual(result["steps"], 1)
            self.assertEqual(result["video_frames"], 2)
            self.assertEqual(result["stop_reason"], "first_success")
            self.assertEqual(result["video_sha256"], sha(args.output/result["video"]))
            self.assertEqual(result["trace_sha256"], sha(args.output/result["trace"]))
            env.env.close.assert_called_once_with()
