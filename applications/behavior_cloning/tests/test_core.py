"""Synthetic contract tests; these do not measure robot success."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch

from nidar_bc.common import contained, load_checkpoint, new_output, sha, write_json
from nidar_bc.data import FORMAT, Windows, load_manifest
from nidar_bc.features import METHODS, feature_bank, inputs, low_frequency
from nidar_bc.frontend import metadata
from nidar_bc.metrics import official_height_success, trajectory_metrics
from nidar_bc.models import make_model
from nidar_bc.prepare import prepare, raw_episode
from nidar_bc.rollout import check_video, panel
from nidar_bc.diagnostics import loss_curve
from nidar_bc import scene

torch.set_num_threads(1)


class CoreTests(unittest.TestCase):
    def test_close_legacy_and_direct_environments(self):
        inner = SimpleNamespace(close=Mock())
        scene.close_env(SimpleNamespace(env=inner))
        inner.close.assert_called_once_with()
        wrapper = SimpleNamespace(close=Mock(), env=inner)
        scene.close_env(wrapper)
        wrapper.close.assert_called_once_with()
        inner.close.assert_called_once_with()
        with self.assertRaises(TypeError):
            scene.close_env(SimpleNamespace())

    def bank(self, steps=3):
        return np.random.RandomState(8).randint(0, 256, (steps, 10, 128, 128)).astype(np.uint8)

    def test_modalities(self):
        bank = self.bank(1)
        a, g, b, c = (inputs(bank, m) for m in METHODS)
        for value in (a, g, b, c):
            self.assertEqual(value.shape, (1, 6, 128, 128))
            np.testing.assert_array_equal(value[:, :4], a[:, :4])
        self.assertFalse(a[:, 4:].any())
        self.assertTrue(g[:, 5].any())
        np.testing.assert_array_equal(g[0, 5], low_frequency(g[0, 4]))
        np.testing.assert_array_equal(b[:, 4], bank[:, 5].astype(np.float32)/255)
        np.testing.assert_array_equal(c[:, :5], b[:, :5])
        self.assertFalse(b[:, 5].any())
        self.assertTrue(c[:, 5].any())

    def test_depth_finite_and_rgb_normalization(self):
        rgb = np.zeros((32, 32, 3), np.uint8)
        gray = np.zeros((32, 32), np.uint8)
        value = feature_bank(rgb, np.zeros((32, 32), np.float32), gray, gray, 220)
        self.assertEqual(value.dtype, np.uint8)
        self.assertEqual(value.shape, (10, 128, 128))
        self.assertFalse(value.any())

    def test_feature_validation(self):
        with self.assertRaises(ValueError):
            inputs(self.bank().astype(np.float32), "film_rgbd")
        with self.assertRaises(ValueError):
            inputs(self.bank(), "unknown")

    def test_residual_initial_equivalence(self):
        torch.manual_seed(12)
        parent = make_model("film_nir").eval()
        child = make_model("film_r_residual").eval()
        child.policy.load_state_dict(parent.state_dict(), strict=True)
        x = torch.from_numpy(inputs(self.bank(2), "film_r_residual"))[None]
        with torch.no_grad():
            np.testing.assert_array_equal(parent(x).numpy(), child(x).numpy())
            changed = x.clone()
            changed[:, :, 5] = 0
            np.testing.assert_array_equal(child(changed).numpy(), child(x).numpy())

    def test_residual_gradient_freezes_parent(self):
        net = make_model("film_r_residual").train()
        x = torch.from_numpy(inputs(self.bank(2), "film_r_residual"))[None]
        before = {k: t.clone() for k, t in net.policy.state_dict().items()}
        opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=.001)
        pred, ref = net(x, return_reference=True)
        loss = ((pred - 0.5)**2).mean() + ((pred-ref)**2).mean()
        loss.backward()
        self.assertTrue(all(p.grad is None for p in net.policy.parameters()))
        self.assertEqual(sum(p.numel() for p in net.parameters() if p.requires_grad), 16704)
        opt.step()
        for k, value in net.policy.state_dict().items():
            self.assertTrue(torch.equal(value, before[k]))
        net.eval()
        zero = x.clone()
        zero[:, :, 5] = 0
        with torch.no_grad():
            np.testing.assert_array_equal(net(zero).numpy(), net(zero, enabled=False).numpy())

    def fixture(self, root):
        rows = []
        for i, split in enumerate(("train", "validation", "test")):
            bank = self.bank(3)
            bank[0, 7:10] = 0
            bank[1, 7:10] = 128
            actions = np.zeros((3, 7), np.float32)
            actions[:, 0] = [0, .2, .4]
            file = root / (split + ".npz")
            np.savez_compressed(file, features=bank, actions=actions)
            rows.append(dict(id=split, source_demo="demo_"+str(i), split=split, file=file.name, frames=3, sha256=sha(file)))
        manifest = dict(format=FORMAT, alignment="obs[t] -> action[t]", history=8,
            preprocessing=metadata(220), action_mean=[0]*7, action_std=[1]*7, episodes=rows)
        write_json(root/"manifest.json", manifest)
        return root/"manifest.json", manifest

    def test_windows_alignment_and_padding(self):
        with tempfile.TemporaryDirectory() as d:
            path, _ = self.fixture(Path(d))
            ds = Windows(path, "film_rgbd", "train")
            x0, y0, _ = ds[0]
            self.assertFalse(bool((x0[:, :3] != 0).any()))
            x1, y1, _ = ds[1]
            self.assertFalse(bool((x1[:-1, :3] != 0).any()))
            self.assertTrue(bool((x1[-1, :3] != 0).any()))
            self.assertAlmostEqual(float(y0[0]), 0)
            self.assertAlmostEqual(float(y1[0]), .2)

    def test_bank_rejects_leakage_hashes_alignment(self):
        with tempfile.TemporaryDirectory() as d:
            path, original = self.fixture(Path(d))
            for mutation in ("leak", "hash", "alignment", "duplicate", "path"):
                value = copy.deepcopy(original)
                if mutation == "leak":
                    value["episodes"][1]["source_demo"] = value["episodes"][0]["source_demo"]
                if mutation == "hash":
                    value["episodes"][0]["sha256"] = "0"*64
                if mutation == "alignment":
                    value["alignment"] = "obs[t] -> action[t+1]"
                if mutation == "duplicate":
                    value["episodes"][1]["id"] = value["episodes"][0]["id"]
                if mutation == "path":
                    value["episodes"][0]["file"] = "../bad.npz"
                write_json(path, value)
                with self.assertRaises(ValueError, msg=mutation):
                    load_manifest(path)

    def test_path_and_output_guards(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                contained(d, "../outside.npz")
            with self.assertRaises(FileExistsError):
                new_output(d)

    def test_success_is_not_relative_height(self):
        self.assertFalse(official_height_success(.83, .80))
        self.assertTrue(official_height_success(.85, .80))
        value = trajectory_metrics([.81, .86, .82], [False, True, False], .81, 2)
        self.assertTrue(value["success"])
        self.assertEqual(value["first_success_step"], 1)
        with self.assertRaises(ValueError):
            trajectory_metrics([.85, .86], [True, True], .85, 1)

    def test_scene_visual_groups_and_material_count(self):
        import xml.etree.ElementTree as ET
        xml = scene.add_distractors("<mujoco><asset></asset><worldbody></worldbody></mujoco>", scene.COUNTS["C4"])
        tree = ET.fromstring(xml)
        self.assertEqual(len(tree.findall(".//body")), 4)
        self.assertTrue(all(g.get("group") == "1" for g in tree.findall(".//geom")))

    def test_video_panel(self):
        value = panel(np.zeros((256, 256, 3), np.uint8), inputs(self.bank(1), "film_r_residual")[0],
                      "film_r_residual", 400, True)
        self.assertEqual(value.shape, (300, 512, 3))
        self.assertEqual(value.dtype, np.uint8)

    def test_video_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"synthetic.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (512, 300))
            self.assertTrue(writer.isOpened())
            try:
                for step in range(3):
                    frame = panel(np.full((256, 256, 3), step*80, np.uint8),
                                  inputs(self.bank(1), "film_rgbd_gray")[0], "film_rgbd_gray", step, False)
                    writer.write(frame)
            finally:
                writer.release()
            self.assertEqual(check_video(path, 3), 3)
            with self.assertRaises(ValueError):
                check_video(path, 4)

    def test_loss_curve(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"synthetic_curve.png"
            history = [dict(epoch=1, train_bc_mse=.4, val_normalized_mse=.5),
                       dict(epoch=2, train_bc_mse=.2, val_normalized_mse=.3)]
            loss_curve(history, path)
            value = cv2.imread(str(path))
            self.assertEqual(value.shape, (576, 960, 3))
            self.assertGreater(float(value.std()), 1)

    def test_raw_validation_and_checksum(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path = root/"input.npz"
            rgb = np.ones((2, 16, 16, 3), np.uint8)
            depth = np.ones((2, 16, 16), np.float32)
            np.savez_compressed(path, rgb=rgb, depth_m=depth, actions=np.full((2, 7), np.nan))
            with self.assertRaises(ValueError):
                raw_episode(path)
            np.savez_compressed(path, rgb=rgb, depth_m=depth, actions=np.zeros((2, 7), np.float32))
            row = dict(id="train", source_demo="demo_0", split="train", file=path.name, sha256="0"*64)
            write_json(root/"episodes.json", dict(alignment="obs[t] -> action[t]", episodes=[row]))
            with self.assertRaisesRegex(ValueError, "checksum"):
                prepare(root/"episodes.json", root/"out", None)
            row["sha256"], row["id"] = sha(path), "../escape"
            write_json(root/"episodes.json", dict(alignment="obs[t] -> action[t]", episodes=[row]))
            with self.assertRaises(ValueError):
                prepare(root/"episodes.json", root/"out", None)
            self.assertFalse((root/"out").exists())

    def test_prepare_train_only_statistics(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            records = []
            for i, split in enumerate(("train", "validation", "test")):
                file = root/(split+".npz")
                rgb = np.full((2, 16, 16, 3), 20 if i == 0 else 200, np.uint8)
                actions = np.full((2, 7), .1*i, np.float32)
                np.savez_compressed(file, rgb=rgb, depth_m=np.ones((2, 16, 16), np.float32), actions=actions)
                records.append(dict(id=split, source_demo="demo_"+str(i), split=split, file=file.name))
            spec = root/"episodes.json"
            write_json(spec, dict(alignment="obs[t] -> action[t]", episodes=records))
            def synthetic_frontend(rgb):
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                return gray, gray
            value = prepare(spec, root/"bank", synthetic_frontend)
            self.assertEqual(value["preprocessing"]["reference_p90"], 20)
            self.assertEqual(value["action_mean"], [0]*7)
            self.assertEqual(cv2.imread(str(root/"bank/input_preview.png")).shape, (310, 768, 3))

    def test_old_torch_fails_closed(self):
        with patch.object(torch, "__version__", "2.5.1"):
            with self.assertRaisesRegex(RuntimeError, "PyTorch >= 2.6"):
                load_checkpoint("does-not-matter.pt")


if __name__ == "__main__":
    unittest.main()
