"""Download selected portable BC policies at a fixed Hub revision and verify SHA-256."""
import argparse
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("film_rgbd", "film_rgbd_gray", "film_nir", "film_r_residual")
spec = importlib.util.spec_from_file_location(
    "nidar_public_weight_downloader", ROOT.parents[1] / "tools/download_weights.py")
downloader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(downloader)


def download(root, methods, seeds, check_only=False):
    catalog = json.loads((ROOT / "policy_downloads.json").read_text())
    if set(methods) - set(METHODS) or set(seeds) - {0, 1, 2} or not methods or not seeds:
        raise ValueError("Choose supported methods and seeds")
    selected = [r for r in catalog["checkpoints"] if r["method"] in methods and r["seed"] in seeds]
    if len(selected) != len(set(methods)) * len(set(seeds)):
        raise ValueError("Policy catalog is incomplete")
    paths = []
    for row in selected:
        artifact = dict(target=row["filename"], filename=catalog["directory"] + "/" + row["filename"],
                        bytes=row["bytes"], sha256=row["sha256"],
                        repo_id=catalog["repository"], revision=catalog["revision"])
        paths.append(downloader.ensure_artifact(Path(root), artifact, check_only=check_only))
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-root", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["film_r_residual"])
    parser.add_argument("--seeds", nargs="+", type=int, choices=(0, 1, 2), default=[0])
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    download(args.weights_root, args.methods, args.seeds, args.check_only)


if __name__ == "__main__":
    main()
