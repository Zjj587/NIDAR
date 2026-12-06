"""Legacy C4 Lift rollout: native 20 Hz, fixed history, explicit stop semantics."""
import argparse
from collections import deque
from pathlib import Path
import re

import cv2
import numpy as np
import torch

from .collect import NOMINAL, step_env
from .common import new_output, policy_checkpoint, seed_all, sha, write_json
from .features import METHODS, feature_bank, inputs
from .frontend import FrozenNidar, metadata
from .metrics import official_height_success, trajectory_metrics


def state_record(env):
    from .scene import TARGET_NAME
    sim = env.env.sim
    body = sim.model.body_name2id(TARGET_NAME)
    if body != env.env.cube_body_id:
        raise ValueError("Scored body differs from the Lift target")
    target = sim.data.body_xpos[body].copy()
    table_z = float(env.env.model.mujoco_arena.table_offset[2])
    success = bool(env.is_success()["task"])
    if success != official_height_success(float(target[2]), table_z):
        raise ValueError("Environment success disagrees with independent height check")
    return dict(state=sim.get_state().flatten().copy(), qpos=sim.data.qpos.copy(),
                target=target, table_z=table_z, success=success)


def panel(front, frame, method, step, success):
    out = np.full((300, 512, 3), 24, np.uint8)
    out[40:296, :256] = cv2.cvtColor(cv2.resize(front, (256, 256)), cv2.COLOR_RGB2BGR)
    rgb = np.clip(frame[:3].transpose(1, 2, 0)*255, 0, 255).astype(np.uint8)
    views = [rgb] + [cv2.cvtColor(np.clip(frame[i]*255, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2RGB) for i in (3, 4, 5)]
    extra = "NIR" if METHODS[method]["nir"] else ("Gray" if method == "film_rgbd_gray" else "Zero")
    aux = {"r": "R (low freq)", "luma": "Gray (low freq)", "zero": "Aux zero"}[METHODS[method]["aux"]]
    for i, (image, label) in enumerate(zip(views, ("RGB", "Depth", extra, aux))):
        x, y = 256 + (i % 2)*128, 40 + (i // 2)*128
        out[y+18:y+126, x:x+128] = cv2.cvtColor(cv2.resize(image, (128, 108)), cv2.COLOR_RGB2BGR)
        cv2.putText(out, label, (x+4, y+13), cv2.FONT_HERSHEY_SIMPLEX, .38, (240, 240, 240), 1)
    cv2.putText(out, method + "  step=" + str(step) + ("  SUCCESS" if success else ""),
                (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .4, (240, 240, 240), 1)
    cv2.putText(out, "Front: display only | Right: policy inputs", (6, 34),
                cv2.FONT_HERSHEY_SIMPLEX, .38, (240, 240, 240), 1)
    return out


def check_video(path, expected):
    reader = cv2.VideoCapture(str(path))
    count = 0
    try:
        while True:
            ok, frame = reader.read()
            if not ok:
                break
            if frame.shape != (300, 512, 3):
                raise ValueError("Unexpected video dimensions")
            count += 1
    finally:
        reader.release()
    if count != expected:
        raise ValueError("Video decode/frame count mismatch")
    return count


def run(args):
    import h5py
    from . import scene
    net, payload = policy_checkpoint(args.checkpoint, args.device)
    prep = payload["preprocessing"]
    if prep != metadata(prep["reference_p90"]):
        raise ValueError("Unsupported frontend metadata")
    demos = args.demos.split(",")
    if len(set(demos)) != len(demos) or not all(re.fullmatch(r"demo_[0-9]+", d) for d in demos):
        raise ValueError("Unique demo IDs required")
    development = set(payload.get("train_demos", []) + payload.get("validation_demos", []))
    if development.intersection(demos) and not args.allow_development:
        raise ValueError("Use held-out demos or explicitly label a development replay")
    seed_all(payload["seed"])
    torch.set_num_threads(2)
    if METHODS[payload["method"]]["nir"] and (args.nidar_root is None or args.weights_root is None):
        raise ValueError("NIR/R policies require --nidar-root and --weights-root")
    generator = FrozenNidar(args.nidar_root, args.weights_root, args.device) if METHODS[payload["method"]]["nir"] else None
    mean, std = (payload[k].numpy() for k in ("action_mean", "action_std"))
    out = new_output(args.output)
    results = []
    source_hash, checkpoint_hash = sha(args.source), sha(args.checkpoint)
    with h5py.File(args.source, "r") as source:
        if any(d not in source["data"] for d in demos):
            raise ValueError("Source demo missing")
        env = scene.create_env(source)
        try:
            if float(env.env.control_freq) != 20.0:
                raise ValueError("Expected 20 Hz control")
            for demo in demos:
                group = source["data"][demo]
                scene.reset_scene(env, group, NOMINAL)
                first = state_record(env)
                if first["success"]:
                    raise ValueError("Initial state already successful")
                records, actions, history = [first], [], deque(maxlen=8)
                video = out / (demo + ".mp4")
                writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 20, (512, 300))
                if not writer.isOpened():
                    raise RuntimeError("Video writer unavailable")
                stop = "horizon"
                first_input = None
                try:
                    for step in range(401):
                        rgb, depth, _ = scene.frame(env)
                        nir, r = generator(rgb) if generator else (np.zeros(rgb.shape[:2], np.uint8),)*2
                        frame = inputs(feature_bank(rgb, depth, nir, r, prep["reference_p90"])[None], payload["method"])[0]
                        if first_input is None:
                            first_input = frame.copy()
                        front, _, _ = scene.frame(env, "agentview")
                        writer.write(panel(front, frame, payload["method"], step, records[-1]["success"]))
                        if step == 400:
                            break
                        if step and records[-1]["success"] and not args.full_horizon:
                            stop = "first_success"
                            break
                        if step and done:
                            stop = "environment_done"
                            break
                        history.append(frame)
                        window = [history[0]] * (8-len(history)) + list(history)
                        with torch.no_grad():
                            prediction = net(torch.from_numpy(np.asarray(window)[None]).to(args.device)).cpu().numpy()[0]
                        action = np.clip(prediction*std+mean, -1, 1).astype(np.float32)
                        if not np.isfinite(action).all():
                            raise ValueError("Non-finite action")
                        _, done = step_env(env, action)
                        actions.append(action)
                        record = state_record(env)
                        if not np.isfinite(record["state"]).all():
                            raise ValueError("Non-finite simulator state")
                        records.append(record)
                finally:
                    writer.release()
                video_frames = check_video(video, len(records))
                z = [float(r["target"][2]) for r in records]
                success = [r["success"] for r in records]
                result = trajectory_metrics(z, success, z[0], len(group["actions"]))
                trace = out / (demo + ".npz")
                np.savez_compressed(trace, actions=np.asarray(actions), states=np.asarray([r["state"] for r in records]),
                    qpos=np.asarray([r["qpos"] for r in records]), target_xyz=np.asarray([r["target"] for r in records]),
                    official_success=np.asarray(success), initial_input=first_input)
                result.update(demo=demo, method=payload["method"], seed=payload["seed"], condition="nominal",
                    stop_reason=stop, requested_horizon=400, full_horizon_requested=args.full_horizon,
                    terminal_success=success[-1], video=video.name, trace=trace.name,
                    video_sha256=sha(video), trace_sha256=sha(trace),
                    checkpoint_sha256=checkpoint_hash, source_sha256=source_hash,
                    development_replay=bool(args.allow_development or demo in development),
                    video_frames=video_frames, control_hz=20)
                results.append(result)
                write_json(out / "episodes.json", results)
        finally:
            scene.close_env(env)
    write_json(out / "summary.json", dict(episodes=len(results), successes=sum(r["success"] for r in results),
        terminal_successes=sum(r["terminal_success"] for r in results),
        stopping="full_horizon_or_environment_done" if args.full_horizon else "first_success_or_done",
        results=results))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--demos", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--nidar-root", type=Path)
    p.add_argument("--weights-root", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--full-horizon", action="store_true")
    p.add_argument("--allow-development", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
