"""Retained NIDAR BC routines. See SOURCE_PROVENANCE.json."""
from __future__ import annotations
import json
import hashlib
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import cv2
import numpy as np
from .common import sha

CAMS = ["agentview", "robot0_eye_in_hand"]


SIZE = 256


TARGET_NAME = "cube_main"


BASE_LIGHT = {
    "diffuse": [0.45, 0.45, 0.45],
    "ambient": [0.02, 0.02, 0.02],
    "specular": [0.05, 0.05, 0.05],
}


SOURCE_RADIUS = float(np.sqrt(0.3**2 + 1.0**2))


SOURCE_Z_OFFSET = 1.50


MATERIALS = {
    "confusable_matte": {"rgba": "0.58 0.015 0.015 1", "specular": "0.0", "shininess": "0.0"},
    "confusable_gloss": {"rgba": "0.70 0.02 0.02 1", "specular": "0.9", "shininess": "0.8"},
    "hetero_blue": {"rgba": "0.02 0.15 0.75 1", "specular": "0.2", "shininess": "0.2"},
    "hetero_green": {"rgba": "0.03 0.55 0.08 1", "specular": "0.05", "shininess": "0.0"},
}


COUNTS = {
    "C2": ["confusable_matte", "confusable_gloss"],
    "C4": ["confusable_matte", "confusable_gloss", "hetero_blue", "hetero_green"],
}


OFFSETS = [
    (-0.15, -0.12),
    (-0.15, 0.12),
    (0.15, -0.12),
    (0.15, 0.12),
]


def create_env(handle):
    import robomimic.utils.env_utils as env_utils
    import robomimic.utils.obs_utils as obs_utils

    obs_utils.initialize_obs_utils_with_obs_specs(
        {"obs": {"low_dim": ["object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"], "image": []}}
    )
    meta = json.loads(handle["data"].attrs["env_args"])
    meta["env_kwargs"].update(camera_names=CAMS, camera_heights=SIZE, camera_widths=SIZE)
    return env_utils.create_env_from_metadata(meta, render=False, render_offscreen=True, use_image_obs=False)


def close_env(env):
    """robomimic 0.1 wraps robosuite but does not expose its close method."""
    close = getattr(env, "close", None)
    if not callable(close):
        close = getattr(getattr(env, "env", None), "close", None)
    if not callable(close):
        raise TypeError("Simulator does not expose a supported close method")
    close()


def add_distractors(xml: str, names: list[str]) -> str:
    material_xml = []
    for name in names:
        attrs = MATERIALS[name]
        material_xml.append(
            f'<material name="multi_{name}" rgba="{attrs["rgba"]}" '
            f'specular="{attrs["specular"]}" shininess="{attrs["shininess"]}" />'
        )
    bodies = []
    for index, name in enumerate(names):
        body_name = f"distractor_{index}"
        joint_name = f"{body_name}_joint0"
        bodies.append(
            f'<body name="{body_name}" pos="0 0 0">'
            '<inertial pos="0 0 0" mass="0.0709209" diaginertia="1.99957e-05 2.01683e-05 2.06128e-05" />'
            f'<joint name="{joint_name}" type="free" />'
            f'<geom name="{body_name}_g0" size="0.0209671 0.0207922 0.0203351" type="box" '
            f'group="1" material="multi_{name}" />'
            f'<site name="{body_name}_site" pos="0 0 0" size="0.002" rgba="0 0 0 0" />'
            '</body>'
        )
    material_block = "".join(material_xml)
    body_block = "".join(bodies)
    if "</asset>" not in xml or "</worldbody>" not in xml:
        raise ValueError("source model XML does not contain expected asset/worldbody blocks")
    return xml.replace("</asset>", material_block + "</asset>", 1).replace("</worldbody>", body_block + "</worldbody>", 1)


def extended_state(original_state, positions: list[np.ndarray]) -> np.ndarray:
    qpos = [original_state.qpos.copy()]
    for position in positions:
        qpos.append(np.concatenate([position, np.asarray([0.0, 0.0, 0.0, 1.0])]))
    qvel = [original_state.qvel.copy(), np.zeros(6 * len(positions), dtype=np.float64)]
    return np.concatenate([[float(original_state.time)], *qpos, *qvel])


def body_projection(sim, camera: str, world: np.ndarray) -> dict:
    camera_id = sim.model.camera_name2id(camera)
    rotation = sim.data.cam_xmat[camera_id].reshape(3, 3).copy()
    camera_position = sim.data.cam_xpos[camera_id].copy()
    view = rotation.T @ (world - camera_position)
    z = -float(view[2])
    focal = (SIZE / 2) / np.tan(sim.model.cam_fovy[camera_id] * np.pi / 360)
    xy = np.asarray([(SIZE - 1) / 2 + focal * view[0] / z, (SIZE - 1) / 2 - focal * view[1] / z])
    return {
        "xy": xy,
        "world": world.copy(),
        "depth": z,
        "in_frame": bool(z > 0 and np.all(xy >= 0) and np.all(xy < SIZE)),
    }


def render_sample(env, camera: str, names: list[str]) -> tuple[np.ndarray, np.ndarray, dict]:
    sim = env.env.sim
    before = sim.get_state().flatten().copy()
    rgb, depth_buffer = sim.render(width=SIZE, height=SIZE, camera_name=camera, depth=True)
    rgb = rgb[::-1].copy()
    depth_buffer = depth_buffer[::-1].copy()
    near = sim.model.vis.map.znear * sim.model.stat.extent
    far = sim.model.vis.map.zfar * sim.model.stat.extent
    depth = near / (1 - depth_buffer * (1 - near / far))
    labels = {}
    all_names = [TARGET_NAME] + [f"distractor_{idx}" for idx in range(len(names))]
    for name in all_names:
        body_id = sim.model.body_name2id(name)
        labels[name] = body_projection(sim, camera, sim.data.body_xpos[body_id].copy())
        x, y = np.round(labels[name]["xy"]).astype(int)
        if labels[name]["in_frame"]:
            sample = depth[int(np.clip(y, 0, SIZE - 1)), int(np.clip(x, 0, SIZE - 1))]
            labels[name]["center_depth_sample"] = float(sample)
            labels[name]["occlusion_depth_proxy"] = bool(labels[name]["depth"] - sample > 0.035)
        else:
            labels[name]["center_depth_sample"] = None
            labels[name]["occlusion_depth_proxy"] = False
    after = sim.get_state().flatten()
    if float(np.max(np.abs(after - before))) >= 1e-12:
        raise AssertionError("render changed simulator state")
    target = labels[TARGET_NAME]
    target_x, target_y = np.round(target["xy"]).astype(int)
    target_patch = rgb[
        max(target_y - 3, 0):min(target_y + 4, SIZE),
        max(target_x - 3, 0):min(target_x + 4, SIZE),
    ]
    target_luma = float(np.median(cv2.cvtColor(target_patch, cv2.COLOR_RGB2GRAY))) if target_patch.size else None
    return rgb, depth.astype(np.float32), {
        "objects": labels,
        "state_sha256": hashlib.sha256(before.tobytes()).hexdigest(),
        "depth_sha256": hashlib.sha256(depth.tobytes()).hexdigest(),
        "rgb_mean": float(rgb.mean()),
        "white_fraction": float(np.mean(np.all(rgb >= 250, axis=-1))),
        "target_patch_luma_median": target_luma,
    }


def source_position(target: np.ndarray, azimuth_deg: float) -> np.ndarray:
    theta = np.deg2rad(azimuth_deg)
    return target + np.asarray([SOURCE_RADIUS * np.cos(theta), SOURCE_RADIUS * np.sin(theta), SOURCE_Z_OFFSET - target[2]])


def native_lights(sim) -> dict:
    fields = ["light_pos", "light_dir", "light_active", "light_diffuse", "light_ambient", "light_specular", "light_castshadow", "light_directional"]
    return {field: getattr(sim.model, field).copy() for field in fields}


def apply_condition(sim, original: dict, target: np.ndarray, spec: dict) -> None:
    for field, value in original.items():
        getattr(sim.model, field)[:] = value
    model = sim.model
    model.light_active[:] = 0
    model.light_active[0] = 1
    model.light_directional[0] = 0
    position = source_position(target, float(spec["azimuth_deg"]))
    direction = target - position
    model.light_pos[0] = position
    model.light_dir[0] = direction / np.linalg.norm(direction)
    scale = float(spec["intensity_scale"])
    for field in ["diffuse", "ambient", "specular"]:
        getattr(model, "light_" + field)[0] = np.asarray(BASE_LIGHT[field], dtype=np.float64) * scale
    model.light_castshadow[0] = int(bool(spec["shadow"]))
    sim.forward()

CAMERA = "robot0_eye_in_hand"
DISTRACTORS = COUNTS["C4"]
SCENE_FILE = Path(__file__)
scene = sys.modules[__name__]

def reset_scene(env, group, condition):
    xml = group.attrs["model_file"]
    if isinstance(xml, bytes):
        xml = xml.decode()
    env.reset_to({"model": xml, "states": np.asarray(group["states"][0], dtype=np.float64)})
    sim = env.env.sim
    initial = sim.get_state()
    lights = scene.native_lights(sim)
    headlight = {name: getattr(sim.model.vis.headlight, name).copy() for name in ["ambient", "diffuse", "specular"]}
    target = sim.data.body_xpos[sim.model.body_name2id(scene.TARGET_NAME)].copy()
    positions = [target + np.asarray([dx, dy, 0.0]) for dx, dy in scene.OFFSETS]
    augmented = scene.add_distractors(xml, DISTRACTORS)
    tree = ET.fromstring(augmented)
    for index in range(4):
        geom = tree.find(f".//geom[@name='distractor_{index}_g0']")
        if geom is None or geom.attrib.get("group") != "1":
            raise AssertionError("collection v3 visual-group contract failed")
    env.reset_to({"model": augmented, "states": scene.extended_state(initial, positions)})
    sim = env.env.sim
    scene.apply_condition(sim, lights, target, {"azimuth_deg": condition["azimuth_deg"],
                          "intensity_scale": condition["scale"], "shadow": condition["shadow"]})
    for name, value in headlight.items():
        getattr(sim.model.vis.headlight, name)[:] = value * condition["headlight_scale"]
    # apply_condition already forwards once, matching source collection.
    # Headlight coefficients are render-only; another forward can change warm starts.
    return {"initial_state_sha256": hashlib.sha256(sim.get_state().flatten().tobytes()).hexdigest(),
            "headlight": {name: getattr(sim.model.vis.headlight, name).tolist() for name in headlight},
            "main_light": {name: getattr(sim.model, "light_" + name)[0].tolist()
                           for name in ["diffuse", "ambient", "specular", "pos", "dir"]},
            "active_lights": sim.model.light_active.tolist(),
            "scene_source": str(SCENE_FILE), "scene_source_sha256": sha(SCENE_FILE)}


def frame(env, camera=CAMERA):
    return scene.render_sample(env, camera, DISTRACTORS)


def visibility_check(env):
    sim = env.env.sim
    ids = [sim.model.geom_name2id(f"distractor_{index}_g0") for index in range(4)]
    rows = []
    for camera in scene.CAMS:
        rgb, _, _ = frame(env, camera)
        changes = []
        for geom in ids:
            original = int(sim.model.geom_group[geom])
            if original != 1:
                raise AssertionError("hidden distractor group")
            try:
                sim.model.geom_group[geom] = 0
                hidden, _, _ = frame(env, camera)
                changes.append(int(np.count_nonzero(np.any(rgb != hidden, axis=2))))
            finally:
                sim.model.geom_group[geom] = original
        if camera == "agentview" and any(count < 4 for count in changes):
            raise AssertionError(f"four distractors not visible in front camera: {changes}")
        rows.append({"camera": camera, "changed_pixels_per_distractor": changes})
    return rows
