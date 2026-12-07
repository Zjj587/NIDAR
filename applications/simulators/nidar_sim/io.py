"""Explicit, hash-bound camera/cloud snapshots; no simulator imports."""
import hashlib
import json
from pathlib import Path
import re

import cv2
import numpy as np

FORMAT = "nidar-simulator-frame-v1"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError("Use a nonempty alphanumeric, hyphen or underscore identifier")
    return value


def rigid(value):
    matrix = np.asarray(value, dtype=np.float64)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-7)
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(abs(np.linalg.det(matrix[:3, :3])), 1, atol=1e-6)):
        raise ValueError("Expected a finite orthogonal 4x4 transform without scale/shear")
    # A reflection is allowed when converting a left-handed UE frame to optical axes.
    return matrix


def intrinsic(value):
    matrix = np.asarray(value, dtype=np.float64)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or matrix[0, 0] <= 0 or matrix[1, 1] <= 0
            or not np.allclose(matrix[2], [0, 0, 1])
            or not np.allclose([matrix[0, 1], matrix[1, 0]], 0)):
        raise ValueError("Expected a finite zero-skew pinhole intrinsic matrix")
    return matrix


def read_xyz(path):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        xyz = np.load(path, allow_pickle=False)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError("NPY point clouds must have exactly three XYZ columns")
    elif path.suffix.lower() == ".ply":
        from plyfile import PlyData
        vertices = PlyData.read(str(path))["vertex"]
        xyz = np.column_stack([vertices[name] for name in ("x", "y", "z")])
    else:
        raise ValueError("Use a PLY with named x/y/z properties or an XYZ NPY")
    xyz = np.asarray(xyz, dtype=np.float64)
    if not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("Point cloud must be nonempty and finite")
    return xyz


def source_file(root, relative):
    root = Path(root).resolve()
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise ValueError("Sensor filenames must be relative to the snapshot")
    path = (root / relative).resolve()
    if root not in path.parents or not path.is_file():
        raise ValueError("Missing sensor file or path outside the snapshot")
    return path


def new_output(path, protected=()):
    path = Path(path).absolute()
    if path.exists() or path.is_symlink():
        raise FileExistsError("Output already exists; choose a fresh directory")
    resolved = path.resolve()
    for item in protected:
        item = Path(item).resolve()
        if resolved == item or resolved in item.parents or item in resolved.parents:
            raise ValueError("Keep outputs separate from input and weight directories")
    resolved.mkdir(parents=True, exist_ok=False)
    return resolved


def validate_camera(camera, image):
    identifier(camera["id"])
    intrinsic(camera["intrinsic"])
    rigid(camera["optical_from_world"])
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected uint8 RGB camera images")
    if image.shape[:2] != (camera["height"], camera["width"]):
        raise ValueError("Camera dimensions differ from the decoded image")


def write_snapshot(output, platform, frame_id, xyz, cameras, protected=(), metadata=None):
    identifier(frame_id)
    if platform not in ("isaacsim", "ue5"):
        raise ValueError("Unsupported simulator")
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("Expected nonempty finite Nx3 world coordinates in meters")
    if not cameras or len({row["id"] for row in cameras}) != len(cameras):
        raise ValueError("Expected nonempty unique cameras")
    for row in cameras:
        validate_camera(row, row["rgb"])
    output = new_output(output, protected)
    manifest = dict(format=FORMAT, status="incomplete", platform=platform, frame_id=frame_id,
                    units="meters", point_coordinates="world", camera_coordinates="right-down-forward",
                    provenance=metadata or {}, cameras=[])
    write_json(output / "manifest.json", manifest)
    np.save(output / "points.npy", xyz, allow_pickle=False)
    manifest["points"] = dict(file="points.npy", count=len(xyz), sha256=sha256(output / "points.npy"))
    for camera in cameras:
        filename = camera["id"] + ".png"
        if not cv2.imwrite(str(output / filename), cv2.cvtColor(camera["rgb"], cv2.COLOR_RGB2BGR)):
            raise RuntimeError("Failed to save a camera image")
        manifest["cameras"].append(dict(id=camera["id"], image=filename, width=camera["width"],
            height=camera["height"], intrinsic=np.asarray(camera["intrinsic"]).tolist(),
            optical_from_world=np.asarray(camera["optical_from_world"]).tolist(), sha256=sha256(output / filename)))
    manifest["status"] = "complete"
    write_json(output / "manifest.json", manifest)
    return output / "manifest.json"


def load_snapshot(path):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text())
    expected = dict(format=FORMAT, status="complete", units="meters", point_coordinates="world",
                    camera_coordinates="right-down-forward")
    if any(manifest.get(k) != v for k, v in expected.items()) or manifest.get("platform") not in ("isaacsim", "ue5"):
        raise ValueError("Unsupported or incomplete simulator snapshot")
    identifier(manifest["frame_id"])
    point_path = source_file(path.parent, manifest["points"]["file"])
    if sha256(point_path) != manifest["points"]["sha256"]:
        raise ValueError("Point cloud checksum mismatch")
    xyz = read_xyz(point_path)
    if len(xyz) != manifest["points"]["count"]:
        raise ValueError("Point count mismatch")
    cameras = manifest["cameras"]
    if not cameras or len({row["id"] for row in cameras}) != len(cameras):
        raise ValueError("Expected nonempty unique cameras")
    for camera in cameras:
        image_path = source_file(path.parent, camera["image"])
        if sha256(image_path) != camera["sha256"]:
            raise ValueError("Camera checksum mismatch")
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Camera image cannot be decoded")
        camera["rgb"] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        validate_camera(camera, camera["rgb"])
    return manifest, xyz
