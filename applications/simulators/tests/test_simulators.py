import argparse
import importlib
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
from plyfile import PlyData, PlyElement

from nidar_sim.geometry import legacy_rpy_pose, map_signal, optical_from_pose, project
from nidar_sim.io import load_snapshot, new_output, read_xyz, rigid, source_file, write_json, write_snapshot
from nidar_sim.isaac_export import export_arrays
from nidar_sim.prepare import parse_legacy_ue, prepare_isaac, prepare_ue
from nidar_sim.run import run


def camera(name="camera_00", value=80):
    return dict(id=name, width=8, height=6, rgb=np.full((6, 8, 3), value, np.uint8),
                intrinsic=[[4, 0, 4], [0, 4, 3], [0, 0, 1]], optical_from_world=np.eye(4))


def args(root, manifest, **changes):
    weights = root / "weights"
    for sub, name in (("stn", "47.pth"), ("irnet", "epoch_010.pth")):
        (weights / sub).mkdir(parents=True, exist_ok=True)
        (weights / sub / name).write_bytes(b"synthetic unit-test placeholder; never loaded")
    values = dict(manifest=manifest, weights_root=weights, output=root / "result", signal="r", remap="none",
                  merge="closest", stn_size=[384, 1248], irnet_size=[384, 960], exposure=.5,
                  device="cpu", check_input=False, viewer="none")
    values.update(changes)
    return argparse.Namespace(**values)


class SimulatorTests(unittest.TestCase):
    def test_usd_forward_and_translation(self):
        pose = np.eye(4)
        pose[:3, 3] = [100, 200, 300]
        row = camera()
        row["optical_from_world"] = optical_from_pose(pose, "usd", .01)
        ids, pixels, depth = project(np.array([[1, 2, 2], [1, 2, 4]]), row)
        np.testing.assert_array_equal(ids, [0])
        np.testing.assert_array_equal(pixels, [[4, 3]])
        np.testing.assert_allclose(depth, [1])

    def test_ue_axes_and_yaw(self):
        row = camera()
        row["optical_from_world"] = optical_from_pose(legacy_rpy_pose([0, 0, 0], [0, 0, 90]), "ue")
        ids, uv, _ = project(np.array([[0, 2, 0], [-1, 2, 1], [0, -2, 0]]), row, "nearest", 1e-6)
        np.testing.assert_array_equal(ids, [0, 1])
        np.testing.assert_array_equal(uv, [[4, 3], [6, 1]])

    def test_pixel_edge_and_sampling(self):
        row = camera()
        xyz = np.array([[-2.01, 0, 2], [1.6, 0, 2], [0, 0, 0]])
        self.assertEqual(project(xyz, row, "floor")[0].tolist(), [1])
        np.testing.assert_array_equal(project(xyz, row, "nearest")[1], [[0, 3], [7, 3]])

    def test_merge_zero_coverage_and_closest(self):
        rows = [camera(), camera("camera_01")]
        rows[1]["optical_from_world"] = np.eye(4)
        rows[1]["optical_from_world"][2, 3] = 1
        xyz = np.array([[0, 0, 2], [0, 0, -2]])
        signals = [np.full((6, 8), .2), np.full((6, 8), .8)]
        for method, expected in (("closest", .2), ("mean", .5), ("min", .2), ("max", .8)):
            result, count = map_signal(xyz, rows, signals, method)
            np.testing.assert_allclose(result, [expected, 0])
            np.testing.assert_array_equal(count, [2, 0])
        result, count = map_signal(xyz, rows[:1], [np.zeros((6, 8))])
        self.assertEqual(count.tolist(), [1, 0])
        self.assertFalse(result.any())

    def test_scaled_pose_rejected(self):
        matrix = np.eye(4)
        matrix[0, 0] = 2
        with self.assertRaises(ValueError):
            rigid(matrix)

    def test_ply_named_properties(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = np.array([(255, 3., 1., 2.)], dtype=[("red", "u1"), ("z", "f4"), ("x", "f4"), ("y", "f4")])
            path = Path(tmp) / "cloud.ply"
            PlyData([PlyElement.describe(data, "vertex")]).write(str(path))
            np.testing.assert_array_equal(read_xyz(path), [[1, 2, 3]])

    def test_snapshot_hash_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_snapshot(Path(tmp) / "snapshot", "isaacsim", "frame_01", [[0, 0, 2]], [camera()])
            info, xyz = load_snapshot(path)
            self.assertEqual(info["status"], "complete")
            np.testing.assert_array_equal(xyz, [[0, 0, 2]])
            np.save(path.parent / "points.npy", [[1, 0, 2]])
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_snapshot(path)

    def test_camera_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_snapshot(Path(tmp) / "snapshot", "ue5", "frame_01", [[0, 0, 2]], [camera()])
            (path.parent / "camera_00.png").write_bytes(b"partial")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_snapshot(path)

    def test_paths_duplicates_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "input").mkdir()
            (root / "secret").write_text("unchanged")
            (root / "input/link").symlink_to(root / "secret")
            for name in ("../secret", "link", str(root / "secret")):
                with self.assertRaises(ValueError):
                    source_file(root / "input", name)
            with self.assertRaises(ValueError):
                new_output(root / "input/result", [root / "input"])
            with self.assertRaises(FileExistsError):
                new_output(root / "input")
            with self.assertRaises(ValueError):
                write_snapshot(root / "out", "ue5", "1", [[0, 0, 1]], [camera(), camera()])
            self.assertFalse((root / "out").exists())

    def test_incomplete_and_nonfinite_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                write_snapshot(root / "out", "isaacsim", "1", [[np.nan, 0, 1]], [camera()])
            self.assertFalse((root / "out").exists())
            path = write_snapshot(root / "good", "isaacsim", "1", [[0, 0, 1]], [camera()])
            data = json.loads(path.read_text())
            data["status"] = "incomplete"
            write_json(path, data)
            with self.assertRaises(ValueError):
                load_snapshot(path)

    def test_isaac_array_export_units(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = camera()
            row["world_from_camera_usd"] = np.eye(4)
            path = export_arrays(Path(tmp) / "out", [[0, 0, -200]], [row], "1", .01)
            info, xyz = load_snapshot(path)
            np.testing.assert_array_equal(xyz, [[0, 0, -2]])
            np.testing.assert_array_equal(project(xyz, info["cameras"][0])[1], [[4, 3]])

    def test_isaac_prepare_explicit_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "raw"
            source.mkdir()
            np.save(source / "points.npy", [[0, 0, -2.]])
            cv2.imwrite(str(source / "image.png"), np.full((6, 8, 3), 80, np.uint8))
            write_json(source / "capture.json", dict(format="nidar-isaac-export-v1", point_coordinates="world",
                meters_per_unit=1, frame_id="001", pointcloud="points.npy", cameras=[dict(id="camera_00", image="image.png",
                width=8, height=6, intrinsic=camera()["intrinsic"], world_from_camera_usd=np.eye(4).tolist())]))
            path = prepare_isaac(source / "capture.json", root / "out")
            self.assertEqual(load_snapshot(path)[0]["platform"], "isaacsim")

    def test_ue_exact_frame_and_units(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            text = "camera0_to_body:\n(x,y,z): 0,0,0\n(r,p,q): 0,0,0\nlidar_to_body:\n(x,y,z): 100,0,0\n(r,p,q): 0,0,0\nFOV=90\nwidth:8 height:6\n"
            (raw / "calibration.txt").write_text(text)
            np.save(raw / "cloud.npy", [[100, 0, 0.]])
            cv2.imwrite(str(raw / "Camera0_AutoSave_001.png"), np.full((6, 8, 3), 100, np.uint8))
            path = prepare_ue(raw, root / "out", "001", .01, "lidar", "cloud.npy")
            info, xyz = load_snapshot(path)
            np.testing.assert_array_equal(xyz, [[2, 0, 0]])
            np.testing.assert_array_equal(project(xyz, info["cameras"][0])[1], [[4, 3]])
            with self.assertRaises(ValueError):
                prepare_ue(raw, root / "bad", "002", .01, "lidar", "cloud.npy")
            self.assertFalse((root / "bad").exists())
            (raw / "calibration.txt").write_text(text + text)
            with self.assertRaises(ValueError):
                parse_legacy_ue(raw / "calibration.txt")

    def test_no_simulator_import_on_module_load(self):
        import sys
        before = set(sys.modules)
        importlib.reload(importlib.import_module("nidar_sim.isaac_export"))
        self.assertFalse({"isaacsim", "omni", "pxr"} & (set(sys.modules) - before))

    def test_run_control_and_artifacts(self):
        def predictor(image):
            shape = image.shape[:2]
            return tuple(np.full(shape, v, np.uint8) for v in (70, 120, 200))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = write_snapshot(root / "input", "isaacsim", "1", [[0, 0, 2], [1, 1, 2], [0, 0, -2]], [camera()])
            config = args(root, path)
            report = run(config, predictor=predictor)
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["projected_points"], 2)
            self.assertFalse(report["metric_ground_truth"])
            result = np.load(config.output / "nidar_intensity.npy")
            np.testing.assert_allclose(result[:, 3], [120 / 255, 120 / 255, 0])
            self.assertIsNotNone(cv2.imread(str(config.output / "camera_00/comparison.png")))
            self.assertIn("projection.npz", report["artifacts"])
            config.output = root / "ih"
            config.signal = "i_hat"
            run(config, predictor=predictor)
            self.assertAlmostEqual(np.load(config.output / "nidar_intensity.npy")[0, 3], 200 / 255, places=6)

    def test_check_only_and_rejected_route_write_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = write_snapshot(root / "input", "ue5", "1", [[0, 0, 2]], [camera()])
            config = args(root, path, check_input=True)
            self.assertEqual(run(config)["status"], "input_checked")
            self.assertFalse(config.output.exists())
            config.signal, config.remap = "i_hat", "waymo"
            with self.assertRaises(ValueError):
                run(config)
            self.assertFalse(config.output.exists())

    def test_no_projected_points_is_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = write_snapshot(root / "input", "isaacsim", "1", [[0, 0, -2]], [camera()])
            config = args(root, path)
            with self.assertRaisesRegex(ValueError, "No points"):
                run(config, predictor=lambda image: tuple(np.zeros(image.shape[:2], np.uint8) for _ in range(3)))
            self.assertEqual(json.loads((config.output / "summary.json").read_text())["status"], "incomplete")


if __name__ == "__main__":
    unittest.main()
