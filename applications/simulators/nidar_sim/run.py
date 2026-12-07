"""Run the public STN/full-IRNet models on a calibrated simulator snapshot."""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import yaml

from .geometry import map_signal, project
from .io import load_snapshot, new_output, sha256, write_json

REPO = Path(__file__).resolve().parents[3]


def public_imports():
    inference = str(REPO / "inference")
    if inference not in sys.path:
        sys.path.insert(0, inference)
    import run_nidar_demo
    return run_nidar_demo


class Predictor:
    def __init__(self, weights, device, stn_size, irnet_size, exposure):
        import torch
        public_imports()
        from src.models.stn_wrapper import STNWrapper
        from src.models.deep_intrinsic_wrapper import DeepIntrinsicWrapper

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; select --device cpu explicitly")
        model = yaml.safe_load((REPO / "inference/configs/deep_intrinsic_public_model.yaml").read_text())["model"]
        self.stn = STNWrapper(str(weights / "stn/47.pth"), image_shape=tuple(stn_size), device=device)
        self.irnet = DeepIntrinsicWrapper(str(weights / "irnet/epoch_010.pth"), image_shape=tuple(irnet_size),
                                         device=device, model_kwargs=model)
        self.exposure = exposure

    def __call__(self, rgb):
        nir = self.stn.process_image(rgb, exp_ratio=self.exposure)
        r, _, intensity, _ = self.irnet.process_image(nir, return_all=True)
        return nir, r, intensity


def image_write(path, image):
    if not cv2.imwrite(str(path), image):
        raise RuntimeError("Image write failed: " + str(path))


def comparison(rgb, nir, reflectance, intensity):
    panels = []
    for title, image in (("RGB", rgb), ("STN pseudo-NIR", nir), ("IRNet R", reflectance), ("IRNet I_hat", intensity)):
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        height = max(1, round(image.shape[0] * 256 / image.shape[1]))
        panel = np.full((height + 28, 256, 3), 255, np.uint8)
        panel[28:] = cv2.resize(image, (256, height), interpolation=cv2.INTER_AREA)
        cv2.putText(panel, title, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, .43, (20, 20, 20), 1, cv2.LINE_AA)
        panels.append(panel)
    return cv2.cvtColor(np.concatenate(panels, axis=1), cv2.COLOR_RGB2BGR)


def run(args, predictor=None):
    manifest_path = Path(args.manifest).resolve()
    manifest, xyz = load_snapshot(manifest_path)
    if args.signal == "i_hat" and args.remap != "none":
        raise ValueError("The I_hat diagnostic route does not use R quantile remapping")
    for size, minimum in ((args.stn_size, 256), (args.irnet_size, 32)):
        if len(size) != 2 or any(x < minimum or x % 32 for x in size):
            raise ValueError("Network dimensions must be multiples of 32; STN >=256, IRNet >=32")
    if not np.isfinite(args.exposure) or args.exposure <= 0:
        raise ValueError("Exposure ratio must be finite and positive")
    weights = Path(args.weights_root).resolve()
    weight_files = [weights / "stn/47.pth", weights / "irnet/epoch_010.pth"]
    if not all(path.is_file() for path in weight_files):
        raise FileNotFoundError("Download the public STN and full IRNet weights first")
    sampling = "floor" if manifest["platform"] == "isaacsim" else "nearest"
    near = .01 if manifest["platform"] == "isaacsim" else 1e-6
    report = dict(status="input_checked", platform=manifest["platform"], frame_id=manifest["frame_id"],
        point_count=len(xyz), camera_count=len(manifest["cameras"]), signal=args.signal, remap=args.remap,
        merge=args.merge, sampling=sampling, near_m=near, stn_size=args.stn_size, irnet_size=args.irnet_size,
        exposure=args.exposure, device=args.device, input_manifest_sha256=sha256(manifest_path),
        input_provenance=manifest.get("provenance", {}))
    if args.check_input:
        return report
    output = new_output(args.output, [manifest_path.parent, weights])
    report["status"] = "incomplete"
    write_json(output / "summary.json", report)
    report["weights"] = {path.parent.name: dict(file=path.name, sha256=sha256(path)) for path in weight_files}
    demo = public_imports()
    predictor = predictor or Predictor(weights, args.device, args.stn_size, args.irnet_size, args.exposure)
    signals = []
    for camera in manifest["cameras"]:
        nir, reflectance, intensity = predictor(camera["rgb"])
        for value in (nir, reflectance, intensity):
            if value.shape != camera["rgb"].shape[:2] or value.dtype != np.uint8:
                raise ValueError("Frontend must return uint8 images at the calibrated resolution")
        directory = output / camera["id"]
        directory.mkdir()
        image_write(directory / "pseudo_nir.png", nir)
        image_write(directory / "reflectance.png", reflectance)
        image_write(directory / "i_hat.png", intensity)
        image_write(directory / "comparison.png", comparison(camera["rgb"], nir, reflectance, intensity))
        ids, uv, _ = project(xyz, camera, sampling, near)
        overlay = cv2.cvtColor(camera["rgb"], cv2.COLOR_RGB2BGR)
        for pixel in uv[::max(1, len(uv) // 3000)]:
            cv2.circle(overlay, tuple(pixel), 1, (20, 230, 20), -1)
        image_write(directory / "projection_overlay.png", overlay)
        signals.append((reflectance if args.signal == "r" else intensity).astype(np.float32) / 255)
    raw, counts = map_signal(xyz, manifest["cameras"], signals, args.merge, sampling, near)
    if not np.any(counts):
        raise ValueError("No points project into any camera; inspect calibration and units")
    final = raw.copy()
    if args.remap != "none":
        from src.stages.stage3_5_remap_intensity import load_quantile_model, apply_quantile_mapping
        name = ("w" if args.remap == "waymo" else "n") + "intensity_mapping_quantile_model.pkl"
        model_path = REPO / "inference/quantile_model" / name
        # Only the trusted bundled calibrations are accepted, never an external pickle.
        final = apply_quantile_mapping(raw, load_quantile_model(model_path))
        report["remap_sha256"] = sha256(model_path)
    raw_cloud, final_cloud = np.column_stack([xyz, raw]), np.column_stack([xyz, final])
    np.save(output / "raw_signal.npy", raw_cloud, allow_pickle=False)
    np.save(output / "nidar_intensity.npy", final_cloud, allow_pickle=False)
    np.savez_compressed(output / "projection.npz", projected_mask=counts > 0, camera_count=counts)
    demo.write_colored_ply(final_cloud, demo.intensity_colors(final), output / "nidar_intensity.ply")
    demo.save_preview_png(raw_cloud, output / "raw_preview.png", 80000)
    demo.save_preview_png(final_cloud, output / "intensity_preview.png", 80000)
    report.update(status="complete", projected_points=int(np.count_nonzero(counts)),
                  projected_fraction=float(np.mean(counts > 0)), positive_signal_points=int(np.count_nonzero(raw > 0)),
                  point_coordinates="world", units="meters", metric_ground_truth=False,
                  projection_note="camera-frustum coverage, not an occlusion visibility test",
                  intensity_min=float(final.min()), intensity_max=float(final.max()))
    report["artifacts"] = {str(path.relative_to(output)): sha256(path) for path in sorted(output.rglob("*"))
                           if path.is_file() and path.name != "summary.json"}
    write_json(output / "summary.json", report)
    if args.viewer == "open3d":
        import open3d as o3d
        o3d.visualization.draw_geometries([o3d.io.read_point_cloud(str(output / "nidar_intensity.ply"))])
    return report


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--manifest", type=Path, required=True)
    result.add_argument("--weights-root", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--signal", choices=("r", "i_hat"), default="r")
    result.add_argument("--remap", choices=("none", "waymo", "nuscenes"), required=True,
                        help="Explicit distribution calibration; not native simulator ground truth")
    result.add_argument("--merge", choices=("closest", "mean", "max", "min"), default="closest")
    result.add_argument("--stn-size", type=int, nargs=2, default=[384, 1248], metavar=("H", "W"))
    result.add_argument("--irnet-size", type=int, nargs=2, default=[384, 960], metavar=("H", "W"))
    result.add_argument("--exposure", type=float, default=.5)
    result.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    result.add_argument("--viewer", choices=("none", "open3d"), default="none")
    result.add_argument("--check-input", action="store_true")
    return result


def main():
    import json
    print(json.dumps(run(parser().parse_args()), indent=2))


if __name__ == "__main__":
    main()
