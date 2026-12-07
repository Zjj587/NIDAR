"""Export a caller-synchronized Isaac snapshot; never launch or step a simulator."""
import numpy as np

from .geometry import meters, optical_from_pose
from .io import write_snapshot


def export_arrays(output, xyz_world, cameras, frame_id, meters_per_unit):
    """Points and USD camera translations must use the same stage units.

    Each camera supplies id, uint8 RGB, intrinsic and world_from_camera_usd.
    Matrices multiply column vectors; transpose a raw Gf.Matrix4d first.
    """
    scale = meters(meters_per_unit)
    converted = []
    for row in cameras:
        image = np.asarray(row["rgb"])
        if image.ndim != 3:
            raise ValueError("Expected a camera RGB image")
        converted.append(dict(id=row["id"], rgb=image, width=image.shape[1], height=image.shape[0],
            intrinsic=row["intrinsic"], optical_from_world=optical_from_pose(row["world_from_camera_usd"], "usd", scale)))
    return write_snapshot(output, "isaacsim", frame_id, np.asarray(xyz_world) * scale, converted,
        metadata=dict(source="caller_synchronized_isaac_snapshot", meters_per_source_unit=scale))


def export_from_stage(output, stage, xyz_world, camera_frames, frame_id, time_code):
    """Read calibrated USD pinhole cameras from an already-running application.

    camera_frames is a sequence of (prim_path, RGB/RGBA array) pairs from one
    frozen scene state. xyz_world is a matching WORLD-frame cloud in stage units,
    not the untransformed local sensor output. time_code is an explicit USD time.
    No app.update, physics step, sensor creation, file deletion or stage save occurs.
    """
    from pxr import Usd, UsdGeom

    scale = UsdGeom.GetStageMetersPerUnit(stage)
    time = Usd.TimeCode(time_code)
    cameras = []
    for index, (path, image) in enumerate(camera_frames):
        image = np.asarray(image)
        if image.ndim != 3 or image.shape[2] not in (3, 4) or image.dtype != np.uint8:
            raise ValueError("Expected Replicator-style uint8 RGB or RGBA")
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid() or not prim.IsA(UsdGeom.Camera):
            raise ValueError("Missing USD camera: " + path)
        camera = UsdGeom.Camera(prim)
        if camera.GetProjectionAttr().Get(time) != UsdGeom.Tokens.perspective:
            raise ValueError("Only perspective pinhole cameras are supported")
        for name in ("fthetaPolyA", "fthetaWidth", "cameraProjectionType", "omni:lensdistortion:model"):
            attr = prim.GetAttribute(name)
            if attr and attr.HasAuthoredValueOpinion():
                raise ValueError("Distorted cameras must be rectified before export")
        offsets = [camera.GetHorizontalApertureOffsetAttr().Get(time), camera.GetVerticalApertureOffsetAttr().Get(time)]
        if not np.allclose(offsets, 0):
            raise ValueError("Nonzero aperture offsets require explicit calibrated intrinsics")
        focal = camera.GetFocalLengthAttr().Get(time)
        horizontal = camera.GetHorizontalApertureAttr().Get(time)
        vertical = camera.GetVerticalApertureAttr().Get(time)
        if min(focal, horizontal, vertical) <= 0:
            raise ValueError("Invalid camera focal length or aperture")
        height, width = image.shape[:2]
        pose = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(time), dtype=float).T
        cameras.append(dict(id=f"camera_{index:02d}", rgb=image[:, :, :3].copy(),
            intrinsic=[[focal * width / horizontal, 0, width / 2],
                       [0, focal * height / vertical, height / 2], [0, 0, 1]],
            world_from_camera_usd=pose))
    return export_arrays(output, xyz_world, cameras, frame_id, scale)
